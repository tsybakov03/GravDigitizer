"""Command-line interface for GravDigitizer."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from gravdigitizer.raster_inspector import inspect_directory


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gravdigitizer")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="inspect TIFF metadata in a directory")
    inspect.add_argument("input_dir", type=Path)
    inspect.add_argument(
        "--output", type=Path, default=Path("data/output/raster_inventory.csv")
    )
    d = sub.add_parser(
        "digitize", help="extract contour candidates from one raster or a directory"
    )
    d.add_argument("input", type=Path)
    d.add_argument(
        "--output",
        required=True,
        type=Path,
        help=".shp/.gpkg path (single raster), output directory (batch)",
    )
    d.add_argument(
        "--format", choices=("shp", "gpkg"), default="shp", help="batch vector format"
    )
    d.add_argument("--report", type=Path, help="JSON report")
    d.add_argument(
        "--manifest",
        type=Path,
        help="batch JSON array of exact raster filenames (one selected version per sheet)",
    )
    g = d.add_argument_group("georeferencing")
    g.add_argument("--crs", help="explicit source CRS override, e.g. EPSG:28420")
    g.add_argument(
        "--target-crs", help="target CRS for geographically referenced output"
    )
    g.add_argument(
        "--max-dimension",
        type=int,
        default=5000,
        help="working image limit (5000; 0=native)",
    )
    g.add_argument("--gcps", type=Path, help="single-image CSV/JSON GCPs (col,row,x,y)")
    g.add_argument("--world-file", type=Path, help="explicit single-image world file")
    reg = g.add_mutually_exclusive_group()
    reg.add_argument(
        "--register-reference",
        type=Path,
        help="georeferenced image of the same sheet (single-image only)",
    )
    reg.add_argument(
        "--register-directory",
        type=Path,
        help="search verified georeferenced raster candidates; refuse ambiguity",
    )
    g.add_argument(
        "--allow-approximate", action="store_true", help="accept approximate georef"
    )
    g.add_argument(
        "--allow-pixel",
        action="store_true",
        help="explicitly export unbound geometry in pixel coordinates without CRS",
    )
    c = d.add_argument_group("contour extraction")
    c.add_argument(
        "--roi",
        nargs=4,
        type=int,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="working pixel ROI; upper bounds exclusive",
    )
    c.add_argument(
        "--min-length", type=float, default=30.0, help="minimum line length in pixels"
    )
    c.add_argument("--min-contour-confidence", type=float, default=0.0)
    c.add_argument("--color-mode", choices=("auto", "dark", "light"), default="auto")
    c.add_argument("--no-auto-frame", action="store_true")
    c.add_argument("--keep-grid", action="store_true")
    c.add_argument("--max-gap-px", type=float)
    c.add_argument("--simplify-px", type=float, default=0.8)
    c.add_argument(
        "--gravity-review",
        action="store_true",
        help="experimental semantic gravity candidate selection; preserve rejected geometry in separate review layer",
    )
    c.add_argument(
        "--gravity-threshold",
        type=float,
        default=0.65,
        help="experimental classification threshold",
    )
    c.add_argument(
        "--remove-label-text",
        action="store_true",
        help="experimental OCR-supported glyph removal/reconnection; requires --gravity-review",
    )
    c.add_argument(
        "--gap-ocr-review",
        action="store_true",
        help="experimental gap-first local RapidOCR proposals in separate review CSV; never changes geometry or writes Z",
    )
    h = d.add_argument_group("optional local hydrographic comparison")
    h.add_argument(
        "--hydro-layer",
        type=Path,
        help="local vector of independently sourced waterways/water boundaries; no network",
    )
    h.add_argument(
        "--hydro-layer-name",
        action="append",
        help="select vector layer names; repeat or comma-separate for multiple layers",
    )
    h.add_argument(
        "--hydro-georef-verified",
        action="store_true",
        help="confirm this sheet's geographic alignment independently; batch requires per-sheet manifest verification",
    )
    h.add_argument(
        "--hydro-source-crs", help="explicit known hydrographic source CRS if needed"
    )
    h.add_argument(
        "--hydro-metric-crs",
        help="projected metre CRS for matching (defaults to metric output CRS)",
    )
    l = d.add_argument_group("contour values")
    mode = l.add_mutually_exclusive_group()
    mode.add_argument(
        "--labels", type=Path, help="manual CSV/JSON anchors (x,y,value); replaces OCR"
    )
    mode.add_argument("--no-ocr", action="store_true")
    l.add_argument(
        "--ocr-engine",
        choices=("tesseract", "rapid"),
        default="tesseract",
        help="local OCR engine; rapid is optional and review-only, never automatic assignment",
    )
    l.add_argument(
        "--ocr-confidence",
        type=float,
        default=0.8,
        help="minimum accepted OCR confidence for automatic assignment",
    )
    l.add_argument(
        "--review-confidence",
        type=float,
        help="optional confidence for unsigned sign-unknown review candidates only; never lowers automatic assignment threshold",
    )
    l.add_argument(
        "--label-distance",
        type=float,
        default=30.0,
        help="maximum label-to-contour association distance in pixels",
    )
    l.add_argument("--label-range", type=float, nargs=2, metavar=("LOW", "HIGH"))
    l.add_argument("--label-step", type=float)
    l.add_argument("--label-scale", type=float, default=1.0)
    l.add_argument("--implicit-decimal-places", type=int, default=0)
    l.add_argument(
        "--hachure-convention",
        choices=("decrease", "increase"),
        help="verified map-specific direction of gravity change indicated by hachures; requires --gravity-review and --label-step",
    )
    l.add_argument(
        "--hachure-tick-px",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(4.0, 22.0),
        help="verified minimum/maximum tick size in working pixels (4,22 default)",
    )
    l.add_argument(
        "--hachure-corridor-px",
        type=float,
        default=3.0,
        help="ring corridor size in working pixels (3 default)",
    )
    l.add_argument(
        "--unsigned-sign",
        type=int,
        choices=(-1, 1),
        help="only when map convention is verified: use -1/1 for unsigned OCR; otherwise reject unsigned",
    )
    d.add_argument(
        "--preview", action="store_true", help="working-size visual QA overlay"
    )
    d.add_argument(
        "--export-anchors", action="store_true", help="CSV anchors for review"
    )
    d.add_argument(
        "--overwrite", action="store_true", help="replace existing generated outputs"
    )
    e = sub.add_parser(
        "evaluate", help="compare generated lines with independent reference"
    )
    e.add_argument("prediction", type=Path)
    e.add_argument("reference", type=Path)
    e.add_argument("--output", type=Path, help="JSON metrics")
    e.add_argument("--tolerance-m", type=float, default=100.0)
    e.add_argument("--value-tolerance", type=float, default=0.01)
    e.add_argument(
        "--arclength-spacing-m",
        type=float,
        help="opt in to tangent-aware one-to-one arclength sample support at this metre spacing",
    )
    e.add_argument(
        "--arclength-angle-deg",
        type=float,
        help="maximum acute tangent angle for arclength mode (default 20 degrees)",
    )
    e.add_argument("--prediction-crs")
    e.add_argument("--reference-crs")
    e.add_argument(
        "--prediction-value-field",
        help="numeric prediction field for label metrics (defaults to Z_mGal when present)",
    )
    e.add_argument(
        "--reference-value-field",
        help="numeric reference field for label metrics (defaults to Z_mGal when present)",
    )
    e.add_argument(
        "--reference-value-scale",
        type=float,
        default=1.0,
        help="explicit conversion of reference numeric convention for metrics only",
    )
    e.add_argument(
        "--prediction-value-scale",
        type=float,
        default=1.0,
        help="explicit conversion of prediction numeric convention for metrics only",
    )
    clip = e.add_mutually_exclusive_group()
    clip.add_argument(
        "--clip-bounds",
        type=float,
        nargs=4,
        metavar=("MIN_X", "MIN_Y", "MAX_X", "MAX_Y"),
    )
    clip.add_argument(
        "--clip-raster",
        type=Path,
        help="full reliable raster footprint (includes blank margins)",
    )
    clip.add_argument(
        "--clip-polygon",
        type=Path,
        help="JSON polygon coordinates or GeoJSON Polygon for reviewed map frame",
    )
    e.add_argument(
        "--clip-crs", help="CRS of clip bounds/polygon, defaults to reference CRS"
    )
    merge = sub.add_parser(
        "merge",
        help="combine selected sheet vectors into a single CRS; preserve provenance and uncertainty",
    )
    merge.add_argument(
        "inputs", nargs="*", type=Path, help="explicit vector files (one per sheet)"
    )
    merge.add_argument(
        "--manifest",
        type=Path,
        help="JSON array of paths or objects {path,sheet}; relative paths resolve against manifest directory",
    )
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("--crs", required=True, help="target CRS, e.g. EPSG:28420")
    merge.add_argument("--report", type=Path, help="JSON merge report")
    merge.add_argument(
        "--no-deduplicate",
        action="store_true",
        help="retain exact same-value duplicate geometry",
    )
    merge.add_argument(
        "--join-tolerance",
        type=float,
        default=0.0,
        help="optional conservative sheet-seam linking, metres in metric CRS; default 0",
    )
    merge.add_argument("--max-angle-deg", type=float, default=25.0)
    merge.add_argument("--overwrite", action="store_true")
    clip_vector = sub.add_parser(
        "clip",
        help="clip one sheet to an independently verified map-frame polygon",
    )
    clip_vector.add_argument("vector", type=Path, help="input Shapefile/GeoPackage")
    clip_vector.add_argument(
        "--polygon",
        type=Path,
        required=True,
        help="JSON coordinate ring or GeoJSON Polygon/MultiPolygon",
    )
    clip_vector.add_argument("--polygon-crs", required=True, help="verified frame CRS")
    clip_vector.add_argument(
        "--output", type=Path, required=True, help="new Shapefile/GeoPackage"
    )
    clip_vector.add_argument(
        "--report", type=Path, help="JSON mapping report (default: output.clip.json)"
    )
    apply = sub.add_parser(
        "apply-values",
        help="apply explicitly approved signed values to exact existing main-layer IDs, without retracing",
    )
    apply.add_argument("vector", type=Path, help="original main Shapefile/GeoPackage")
    apply.add_argument(
        "--review",
        type=Path,
        required=True,
        help="edited values_review.csv with explicit approvals",
    )
    apply.add_argument(
        "--output", type=Path, required=True, help="new Shapefile/GeoPackage"
    )
    apply.add_argument(
        "--report",
        type=Path,
        help="JSON audit report (default output.applied_values.json)",
    )
    apply.add_argument(
        "--replace-existing",
        action="store_true",
        help="permit approved changes to existing non-null values",
    )
    restore = sub.add_parser(
        "apply-gap-restorations",
        help="apply explicitly approved, fingerprint-bound main-to-main gap plan",
    )
    restore.add_argument("plan", type=Path)
    restore.add_argument("--output", type=Path, required=True)
    restore.add_argument("--report", type=Path)
    qc = sub.add_parser(
        "qc",
        help="read-only geometry/schema/quality audit; flags are review suggestions",
    )
    qc.add_argument("vector", type=Path, help="input Shapefile/GeoPackage")
    qc.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSON audit report (not a filtered vector)",
    )
    qc.add_argument("--short-length-m", type=float, default=50.0)
    qc.add_argument("--long-length-m", type=float, default=10000.0)
    qc.add_argument(
        "--near-distance-m",
        type=float,
        default=15.0,
        help="near-coincidence threshold (0 disables)",
    )
    qc.add_argument("--near-length-ratio", type=float, default=0.85)
    qc.add_argument("--confidence-threshold", type=float, default=0.5)
    qc.add_argument(
        "--expect-sheet",
        action="append",
        default=None,
        help="expected physical sheet ID; repeat as needed",
    )
    review = sub.add_parser(
        "review",
        help="create an offline browser tool to click/approve label anchors or GCPs",
    )
    review.add_argument("input", type=Path)
    review.add_argument(
        "--output", type=Path, required=True, help="HTML file (open locally in browser)"
    )
    review.add_argument("--mode", choices=("labels", "gcps"), default="labels")
    review.add_argument(
        "--anchors",
        type=Path,
        help="optional existing candidate CSV/JSON; imported values require explicit approval",
    )
    review.add_argument("--max-dimension", type=int, default=5000)
    review.add_argument(
        "--crs",
        help="verified CRS (label mode raster transform; GCP mode informational only)",
    )
    cfg = review.add_mutually_exclusive_group()
    cfg.add_argument(
        "--gcps", type=Path, help="label mode: same GCPs used when digitizing"
    )
    cfg.add_argument(
        "--world-file",
        type=Path,
        help="label mode: same world-file used when digitizing",
    )
    review.add_argument("--overwrite", action="store_true")
    ocr_review = sub.add_parser(
        "ocr-review", help="standalone native-pixel local RapidOCR proposals; never trace or assign Z"
    )
    ocr_review.add_argument("input", type=Path)
    ocr_review.add_argument("--output", type=Path, required=True, help="fresh CSV (+ .review.json provenance) or JSON")
    ocr_review.add_argument("--max-groups", type=int, default=200, help="candidate group budget (1–1000; 200 default, 500 for more review proposals)")
    ocr_review.add_argument("--ocr-confidence", type=float, default=0.8)
    ocr_review.add_argument("--roi", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"), help="native pixel ROI; upper bounds exclusive")
    ocr_review.add_argument("--label-range", nargs=2, type=float, metavar=("LOW", "HIGH"))
    ocr_review.add_argument("--label-step", type=float)
    ocr_review.add_argument("--label-scale", type=float, default=1.0)
    ocr_review.add_argument("--implicit-decimal-places", type=int, default=0)
    hydro_review = sub.add_parser(
        "hydro-review", help="standalone local hydrographic interval evidence; never cut or classify a contour"
    )
    hydro_review.add_argument("--input", type=Path, required=True)
    hydro_review.add_argument("--hydro-layer", type=Path, required=True)
    hydro_review.add_argument("--output", type=Path, required=True, help="fresh GeoPackage (+ .gpkg.review.json)")
    hydro_review.add_argument("--metric-crs", required=True, help="appropriate projected metre CRS (not Web Mercator)")
    hydro_review.add_argument("--input-layer", help="one candidate layer; required for multi-layer input")
    hydro_review.add_argument("--hydro-layer-name", action="append", help="repeat to select local hydrographic layers")
    hydro_review.add_argument("--hydro-source-crs", help="explicit independently known CRS for hydro layer without CRS metadata")
    hydro_review.add_argument("--min-run-m", type=float, default=300.0, help="minimum continuous aligned sample run in metres (300 default)")
    candidate_review = sub.add_parser(
        "review-candidates", help="offline assisted review of completed automatic candidates; no input changes"
    )
    candidate_review.add_argument("manifest", type=Path, help="exact completed source manifest")
    candidate_review.add_argument("--session", type=Path, required=True, help="separate review session folder (fresh or exact resume)")
    candidate_review.add_argument("--draft-output", type=Path, help="optional exact completed automatic draft directory")
    candidate_review.add_argument("--no-browser", action="store_true", help="print the local review URL without opening a browser")
    return parser


def _inspect(args):
    if not args.input_dir.is_dir():
        print(
            f"Error: input directory does not exist: {args.input_dir}", file=sys.stderr
        )
        return 2
    try:
        processed, failed = inspect_directory(args.input_dir, args.output)
    except FileNotFoundError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    print(f"Processed {processed} TIFF file(s); failed {failed}. CSV: {args.output}")
    return 0


def _number(value, name, maximum=None, strict=False):
    if (
        not math.isfinite(value)
        or value < 0
        or (strict and value == 0)
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(f"Invalid {name}: {value}")


def _manifest_entries(path, files, options):
    """Select exact scan names, with independently verified per-sheet controls."""
    import json
    from dataclasses import replace

    from rasterio.crs import CRS

    from gravdigitizer.pipeline import load_gcps_with_hash, parse_gcps

    entries = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(entries, dict):
        entries = entries.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Digitize manifest must be a nonempty JSON array")
    known = {p.name: p for p in files}
    result = []
    used = set()
    allowed = {
        "file",
        "unsigned_sign",
        "label_range",
        "label_step",
        "label_scale",
        "implicit_decimal_places",
        "use_ocr",
        "review_confidence",
        "ocr_engine",
        "crs",
        "gcps",
        "roi",
        "max_dimension",
        "gravity_review",
        "gravity_threshold",
        "remove_label_text",
        "gap_ocr_review",
        "hachure_convention",
        "hachure_tick_px",
        "hachure_corridor_px",
        "hydro_layer",
        "hydro_layer_names",
        "hydro_georef_verified",
        "hydro_source_crs",
        "hydro_metric_crs",
    }
    for entry in entries:
        if isinstance(entry, str):
            name = entry
            overrides = {}
        elif isinstance(entry, dict) and isinstance(entry.get("file"), str):
            if set(entry) - allowed:
                raise ValueError(
                    f"Unknown manifest fields: {sorted(set(entry) - allowed)}"
                )
            name = entry["file"]
            overrides = {k: v for k, v in entry.items() if k != "file"}
        else:
            raise TypeError(
                "Manifest entry must be exact raster filename or {file,...convention}"
            )
        if name not in known or name in used:
            raise ValueError(f"Unknown or duplicate raster in manifest: {name}")
        used.add(name)
        if "unsigned_sign" in overrides and overrides["unsigned_sign"] not in (
            None,
            -1,
            1,
        ):
            raise ValueError(f"Invalid unsigned_sign for {name}; use -1, 1, or null")
        if "label_range" in overrides and overrides["label_range"] is not None:
            value = overrides["label_range"]
            if (
                not isinstance(value, list)
                or len(value) != 2
                or not all(
                    isinstance(v, (int, float)) and math.isfinite(v) for v in value
                )
                or value[0] > value[1]
            ):
                raise ValueError(f"Invalid label_range for {name}")
            overrides["label_range"] = tuple(value)
        for field in ("label_step", "label_scale"):
            if field in overrides and (
                overrides[field] is not None or field == "label_scale"
            ):
                _number(overrides[field], field, strict=True)
        if "implicit_decimal_places" in overrides and (
            not isinstance(overrides["implicit_decimal_places"], int)
            or not 0 <= overrides["implicit_decimal_places"] <= 6
        ):
            raise ValueError(f"Invalid implicit_decimal_places for {name}")
        if "ocr_engine" in overrides and overrides["ocr_engine"] not in (
            "tesseract",
            "rapid",
        ):
            raise ValueError(f"Invalid ocr_engine for {name}; use tesseract or rapid")
        if (
            "review_confidence" in overrides
            and overrides["review_confidence"] is not None
        ):
            value = overrides["review_confidence"]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Invalid review_confidence for {name}")
            _number(value, "review confidence", 1.0)
        if "use_ocr" in overrides and not isinstance(overrides["use_ocr"], bool):
            raise TypeError(f"use_ocr must be true or false for {name}")
        if "crs" in overrides and overrides["crs"] is not None:
            value = overrides["crs"]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"CRS for {name} must be a nonempty verified CRS string"
                )
            try:
                CRS.from_user_input(value)
            except Exception as error:
                raise ValueError(f"Invalid CRS for {name}: {error}") from error
        if "gcps" in overrides:
            value = overrides["gcps"]
            if isinstance(value, str) and value.strip():
                gcp_path = path.parent / value
                try:
                    overrides["gcps"], overrides["gcps_source_sha256"] = (
                        load_gcps_with_hash(gcp_path)
                    )
                except (ValueError, OSError) as error:
                    raise ValueError(f"Invalid GCP file for {name}: {error}") from error
                overrides["gcps_source"] = gcp_path
            elif isinstance(value, list):
                overrides["gcps"] = parse_gcps(value)
                overrides["gcps_source"] = None
                overrides["gcps_source_sha256"] = None
            elif value is None:
                overrides["gcps_source"] = None
                overrides["gcps_source_sha256"] = None
            else:
                raise ValueError(
                    f"GCPs for {name} must be an inline array, relative CSV/JSON path, or null"
                )
            if overrides["gcps"] is not None and not overrides.get("crs", options.crs):
                raise ValueError(f"Explicit verified CRS required with GCPs for {name}")
        if "roi" in overrides and overrides["roi"] is not None:
            box = overrides["roi"]
            if (
                not isinstance(box, list)
                or len(box) != 4
                or not all(type(v) is int for v in box)
                or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])
            ):
                raise ValueError(
                    f"ROI for {name} must be [X0,Y0,X1,Y1] with ordered nonnegative integer working pixels"
                )
            overrides["roi"] = tuple(box)
        if "max_dimension" in overrides:
            value = overrides["max_dimension"]
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(
                    f"max_dimension for {name} must be a nonnegative integer or null (native)"
                )
            overrides["max_dimension"] = value or None
        for field in (
            "gravity_review",
            "remove_label_text",
            "hydro_georef_verified",
            "gap_ocr_review",
        ):
            if field in overrides and type(overrides[field]) is not bool:
                raise ValueError(f"{field} must be true or false for {name}")
        if "gravity_threshold" in overrides:
            val = overrides["gravity_threshold"]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Invalid gravity_threshold for {name}")
            _number(val, "gravity threshold", 0.95)
            if val < 0.5:
                raise ValueError(f"gravity_threshold must be 0.5..0.95 for {name}")
        if "hachure_convention" in overrides and overrides[
            "hachure_convention"
        ] not in (None, "decrease", "increase"):
            raise ValueError(f"Unknown hachure convention for {name}")
        if "hachure_tick_px" in overrides:
            value = overrides["hachure_tick_px"]
            if (
                not isinstance(value, list)
                or len(value) != 2
                or not all(type(v) in (float, int) for v in value)
            ):
                raise ValueError(f"hachure_tick_px must be [MIN,MAX] for {name}")
            overrides["hachure_tick_px"] = tuple(value)
        if "hachure_corridor_px" in overrides and type(
            overrides["hachure_corridor_px"]
        ) not in (int, float):
            raise ValueError(f"Invalid hachure_corridor_px for {name}")
        if "hydro_layer" in overrides and overrides["hydro_layer"] is not None:
            value = overrides["hydro_layer"]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"hydro_layer for {name} must be a local path or null")
            overrides["hydro_layer"] = path.parent / value
        if (
            "hydro_layer_names" in overrides
            and overrides["hydro_layer_names"] is not None
        ):
            value = overrides["hydro_layer_names"]
            if (
                not isinstance(value, list)
                or not value
                or any(not isinstance(v, str) or not v.strip() for v in value)
                or len(set(value)) != len(value)
            ):
                raise ValueError(
                    f"hydro_layer_names for {name} must be unique nonempty layer names"
                )
            overrides["hydro_layer_names"] = tuple(value)
        for field in ("hydro_source_crs", "hydro_metric_crs"):
            if field in overrides and overrides[field] is not None:
                value = overrides[field]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Invalid {field} for {name}")
                CRS.from_user_input(value)
        sheet = replace(options, **overrides)
        hmin, hmax = sheet.hachure_tick_px
        if (
            not all(math.isfinite(v) for v in (hmin, hmax, sheet.hachure_corridor_px))
            or not 0 < sheet.hachure_corridor_px < hmin < hmax
        ):
            raise ValueError(
                f"Hachure distances require 0 < corridor < min tick < max tick for {name}"
            )
        if sheet.hydro_layer is not None:
            if sheet.hydro_layer.suffix.casefold() not in {".shp", ".gpkg", ".geojson"}:
                raise ValueError(
                    f"hydro_layer for {name} requires local .shp, .gpkg or .geojson"
                )
            if not sheet.gravity_review or not sheet.hydro_layer.is_file():
                raise ValueError(
                    f"Local hydro_layer requires existing file and gravity_review for {name}"
                )
        elif (
            sheet.hydro_georef_verified
            or sheet.hydro_layer_names
            or sheet.hydro_source_crs
            or sheet.hydro_metric_crs
        ):
            raise ValueError(f"Hydrographic options require hydro_layer for {name}")
        if sheet.gap_ocr_review and (
            not sheet.gravity_review
            or not sheet.remove_label_text
            or not sheet.use_ocr
            or sheet.ocr_engine != "rapid"
            or sheet.labels_file is not None
        ):
            raise ValueError(
                f"gap_ocr_review requires gravity_review, remove_label_text and local rapid OCR for {name}"
            )
        if sheet.remove_label_text and not sheet.gravity_review:
            raise ValueError(f"remove_label_text requires gravity_review for {name}")
        if sheet.hachure_convention is not None and (
            not sheet.gravity_review or sheet.label_step is None
        ):
            raise ValueError(
                f"hachure_convention requires gravity_review and verified label_step for {name}"
            )
        result.append((known[name], sheet))
    return result


def _digitize(args):
    import os

    import cv2

    cv2.setNumThreads(2)
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    from gravdigitizer.georef import discover_rasters
    from gravdigitizer.pipeline import (
        DigitizeOptions,
        digitize_raster,
        load_gcps_with_hash,
        write_report,
    )

    try:
        if not args.input.exists():
            raise FileNotFoundError(f"Input does not exist: {args.input}")
        batch = args.input.is_dir()
        for value, name, maximum, strict in (
            (args.min_length, "minimum length", None, True),
            (args.min_contour_confidence, "contour confidence", 1.0, False),
            (args.ocr_confidence, "OCR confidence", 1.0, False),
            (args.label_distance, "label distance", None, True),
            (args.label_scale, "label scale", None, True),
            (args.simplify_px, "simplification", None, False),
            (args.gravity_threshold, "gravity threshold", 0.95, False),
        ):
            _number(value, name, maximum, strict)
        if args.review_confidence is not None:
            _number(args.review_confidence, "review confidence", 1.0)
        hmin, hmax = args.hachure_tick_px
        if (
            not all(math.isfinite(v) for v in (hmin, hmax, args.hachure_corridor_px))
            or not 0 < args.hachure_corridor_px < hmin < hmax
        ):
            raise ValueError(
                "Hachure distances require 0 < corridor < min tick < max tick"
            )
        if args.gravity_threshold < 0.5:
            raise ValueError("--gravity-threshold must be 0.5..0.95")
        if batch and args.hydro_georef_verified:
            raise ValueError(
                "Batch hydrographic georef verification must be per-sheet in manifest"
            )
        if args.hydro_layer_name:
            args.hydro_layer_name = [
                part.strip()
                for item in args.hydro_layer_name
                for part in item.split(",")
            ]
        if args.hydro_layer is not None:
            if args.hydro_layer.suffix.casefold() not in {".shp", ".gpkg", ".geojson"}:
                raise ValueError(
                    "--hydro-layer requires local .shp, .gpkg or .geojson (no VRT/remote sources)"
                )
            if not args.gravity_review or not args.hydro_layer.is_file():
                raise ValueError(
                    "--hydro-layer requires existing local file and --gravity-review"
                )
        elif (
            args.hydro_georef_verified
            or args.hydro_layer_name
            or args.hydro_source_crs
            or args.hydro_metric_crs
        ):
            raise ValueError("Hydrographic options require --hydro-layer")
        if args.hydro_layer_name and (
            any(not n.strip() for n in args.hydro_layer_name)
            or len(set(args.hydro_layer_name)) != len(args.hydro_layer_name)
        ):
            raise ValueError("--hydro-layer-name values must be nonempty and unique")
        if args.gap_ocr_review and (
            not args.gravity_review
            or not args.remove_label_text
            or args.no_ocr
            or args.ocr_engine != "rapid"
            or args.labels is not None
        ):
            raise ValueError(
                "--gap-ocr-review requires --gravity-review --remove-label-text --ocr-engine rapid and no --labels/--no-ocr"
            )
        if args.remove_label_text and not args.gravity_review:
            raise ValueError("--remove-label-text requires --gravity-review")
        if args.hachure_convention is not None and (
            not args.gravity_review or args.label_step is None
        ):
            raise ValueError(
                "--hachure-convention requires --gravity-review and verified --label-step"
            )
        if args.max_gap_px is not None:
            _number(args.max_gap_px, "maximum gap")
        if args.label_step is not None:
            _number(args.label_step, "label step", strict=True)
        if args.max_dimension < 0:
            raise ValueError("--max-dimension cannot be negative")
        if args.label_range is not None and (
            not all(math.isfinite(x) for x in args.label_range)
            or args.label_range[0] > args.label_range[1]
        ):
            raise ValueError("Invalid --label-range: LOW must be <= HIGH")
        if not 0 <= args.implicit_decimal_places <= 6:
            raise ValueError("--implicit-decimal-places must be between 0 and 6")
        if not batch and args.manifest is not None:
            raise ValueError("--manifest requires a directory input")
        if batch and any(
            x is not None
            for x in (
                args.gcps,
                args.world_file,
                args.labels,
                args.roi,
                args.register_reference,
            )
        ):
            raise ValueError(
                "GCPs, world-file, labels, ROI and register-reference apply to only one image"
            )
        if args.gcps is not None and args.world_file is not None:
            raise ValueError("Use either GCPs or world file, not both")
        if args.register_directory is not None and not args.register_directory.is_dir():
            raise ValueError(
                f"Registration directory does not exist: {args.register_directory}"
            )
        for p in (args.register_reference, args.labels, args.world_file, args.gcps):
            if p is not None and not p.is_file():
                raise ValueError(f"File does not exist: {p}")
        saved_gcps, saved_gcp_digest = (
            load_gcps_with_hash(args.gcps) if args.gcps else (None, None)
        )
        options = DigitizeOptions(
            crs=args.crs,
            target_crs=args.target_crs,
            gcps=saved_gcps,
            gcps_source=args.gcps,
            gcps_source_sha256=saved_gcp_digest,
            world_file=args.world_file,
            roi=tuple(args.roi) if args.roi else None,
            min_length_px=args.min_length,
            min_contour_confidence=args.min_contour_confidence,
            color_mode=args.color_mode,
            auto_frame=not args.no_auto_frame,
            remove_grid=not args.keep_grid,
            max_gap_px=args.max_gap_px,
            simplify_px=args.simplify_px,
            gravity_review=args.gravity_review,
            gravity_threshold=args.gravity_threshold,
            remove_label_text=args.remove_label_text,
            gap_ocr_review=args.gap_ocr_review,
            hydro_layer=args.hydro_layer,
            hydro_layer_names=tuple(args.hydro_layer_name)
            if args.hydro_layer_name
            else None,
            hydro_georef_verified=args.hydro_georef_verified,
            hydro_source_crs=args.hydro_source_crs,
            hydro_metric_crs=args.hydro_metric_crs,
            hachure_convention=args.hachure_convention,
            hachure_tick_px=tuple(args.hachure_tick_px),
            hachure_corridor_px=args.hachure_corridor_px,
            max_dimension=args.max_dimension or None,
            labels_file=args.labels,
            use_ocr=not args.no_ocr,
            ocr_engine=args.ocr_engine,
            ocr_confidence=args.ocr_confidence,
            review_confidence=args.review_confidence,
            label_distance=args.label_distance,
            label_range=tuple(args.label_range) if args.label_range else None,
            label_step=args.label_step,
            label_scale=args.label_scale,
            implicit_decimal_places=args.implicit_decimal_places,
            unsigned_sign=args.unsigned_sign,
            register_reference=args.register_reference,
            register_directory=args.register_directory,
            allow_approximate=args.allow_approximate,
            allow_pixel=args.allow_pixel,
            preview=args.preview,
            export_anchors=args.export_anchors,
            overwrite=args.overwrite,
        )
        if batch:
            if args.output.suffix.lower() in {".shp", ".gpkg"} or (
                args.output.exists() and not args.output.is_dir()
            ):
                raise ValueError("Directory input requires an output directory")
            if args.output.resolve() == args.input.resolve():
                raise ValueError("Use separate input and output directories")
            files = list(discover_rasters(args.input))
            selected = (
                _manifest_entries(args.manifest, files, options)
                if args.manifest is not None
                else [(p, options) for p in files]
            )
            if not selected:
                raise FileNotFoundError(
                    f"No supported raster files found in {args.input}"
                )
            jobs = [
                (p, args.output / f"{p.name}.{args.format}", sheet_options)
                for p, sheet_options in selected
            ]
            names = [str(out).casefold() for _, out, _ in jobs]
            if len(set(names)) != len(names):
                raise ValueError(
                    "Batch output filename collision; run case-duplicate raster files separately"
                )
            report_path = args.report or args.output / "report.json"
        else:
            if args.output.suffix.lower() not in {".shp", ".gpkg"}:
                raise ValueError("Single-image output must end in .shp or .gpkg")
            jobs = [(args.input, args.output, options)]
            report_path = args.report or args.output.with_suffix(".report.json")
        if report_path.suffix.lower() != ".json":
            raise ValueError("--report must end in .json")
        protected = {p.resolve() for p, _, _ in jobs} | {
            p.resolve()
            for p in (
                args.gcps,
                args.labels,
                args.world_file,
                args.register_reference,
                args.manifest,
            )
            if p is not None
        }
        protected.update(
            sheet.gcps_source.resolve()
            for _, _, sheet in jobs
            if sheet.gcps_source is not None
        )
        protected.update(
            sheet.hydro_layer.resolve()
            for _, _, sheet in jobs
            if sheet.hydro_layer is not None
        )
        if report_path.resolve() in protected:
            raise ValueError("Report would overwrite an input")
        if report_path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Report exists: {report_path}; use --overwrite to replace"
            )
    except (OSError, ValueError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    results = []
    warnings = (
        [
            "One independent result per raster; original/rectified or overlapping sheets are not silently fused."
        ]
        if batch
        else []
    )
    for input_path, output_path, sheet_options in jobs:
        try:
            result = digitize_raster(input_path, output_path, sheet_options)
        except Exception as error:  # noqa: BLE001 - individual failure must not discard other completed maps
            result = {
                "input": str(input_path),
                "output_requested": str(output_path),
                "output": None,
                "status": "failed",
                "reason": str(error),
            }
        results.append(result)
        if result["status"] == "completed":
            print(
                f"{input_path.name}: {result['contour_count']} contour(s); {result['labeled_count']} labeled. {result['output']}",
                flush=True,
            )
        else:
            print(
                f"{input_path.name}: {result['status']}: {result.get('reason')}",
                file=sys.stderr,
                flush=True,
            )
        counts = dict(Counter(r["status"] for r in results))
        try:
            write_report(
                report_path,
                {
                    "input": str(args.input),
                    "counts": counts,
                    "warnings": warnings,
                    "maps": results,
                    "processed_maps": len(results),
                    "planned_maps": len(jobs),
                    "run_complete": len(results) == len(jobs),
                },
            )
        except (OSError, ValueError, TypeError) as error:
            print(f"Error checkpointing report: {error}", file=sys.stderr)
            return 1
    print(
        f"Completed {counts.get('completed', 0)}/{len(results)} map(s); report: {report_path}"
    )
    return 0 if all(r["status"] == "completed" for r in results) else 1


def _evaluate(args):
    import json

    from gravdigitizer.evaluate import evaluate_contours
    from gravdigitizer.pipeline import write_report

    try:
        _number(args.tolerance_m, "spatial tolerance", strict=True)
        _number(args.value_tolerance, "value tolerance")
        clip_to = tuple(args.clip_bounds) if args.clip_bounds else None
        clip_crs = args.clip_crs
        if clip_to is not None and (
            not all(math.isfinite(x) for x in clip_to)
            or clip_to[0] >= clip_to[2]
            or clip_to[1] >= clip_to[3]
        ):
            raise ValueError("--clip-bounds must be ordered MIN_X MIN_Y MAX_X MAX_Y")
        if args.clip_polygon is not None:
            from shapely.geometry import Polygon, shape

            raw = json.loads(args.clip_polygon.read_text(encoding="utf-8-sig"))
            clip_to = (
                shape(raw.get("geometry", raw))
                if isinstance(raw, dict)
                else Polygon(raw)
            )
            if (
                clip_to.geom_type not in {"Polygon", "MultiPolygon"}
                or clip_to.is_empty
                or not clip_to.is_valid
                or clip_to.area <= 0
            ):
                raise ValueError("Invalid clip polygon")
        if args.clip_raster is not None:
            if args.clip_crs is not None:
                raise ValueError("--clip-raster uses its own CRS; omit --clip-crs")
            from shapely.geometry import Polygon

            from gravdigitizer.georef import load_raster

            r = load_raster(args.clip_raster, max_dimension=5000)
            if r.transform is None or r.crs is None or getattr(r, "approximate", False):
                raise ValueError("--clip-raster requires reliably georeferenced image")
            clip_to = Polygon(
                [
                    r.transform * (x, y)
                    for x, y in [
                        (0, 0),
                        (r.width, 0),
                        (r.width, r.height),
                        (0, r.height),
                    ]
                ]
            )
            clip_crs = r.crs
        if args.output is not None:
            if args.output.suffix.lower() != ".json":
                raise ValueError("Evaluation --output must end in .json")
            if args.output.resolve() in {
                args.prediction.resolve(),
                args.reference.resolve(),
            }:
                raise ValueError("Evaluation output would overwrite input vectors")
        metrics = evaluate_contours(
            args.prediction,
            args.reference,
            tolerance_m=args.tolerance_m,
            value_tolerance=args.value_tolerance,
            prediction_crs=args.prediction_crs,
            reference_crs=args.reference_crs,
            prediction_value_field=args.prediction_value_field,
            reference_value_field=args.reference_value_field,
            reference_value_scale=args.reference_value_scale,
            prediction_value_scale=args.prediction_value_scale,
            clip_to=clip_to,
            clip_crs=clip_crs,
            arclength_spacing_m=args.arclength_spacing_m,
            arclength_angle_deg=args.arclength_angle_deg,
        )
        if args.clip_raster is not None:
            metrics["clip_note"] = (
                "Full working raster extent including blank border and, if rectified, bounding blank regions. Use a reviewed frame polygon for map-area metrics."
            )
        if args.output is not None:
            write_report(args.output, metrics)
        print(
            json.dumps(
                metrics, ensure_ascii=False, indent=2, allow_nan=False, default=str
            )
        )
        return 0
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


def _merge(args):
    import json

    from gravdigitizer.merge import SheetLayer, merge_layers
    from gravdigitizer.pipeline import write_report

    try:
        _number(args.join_tolerance, "join tolerance")
        _number(args.max_angle_deg, "maximum angle", 90.0, strict=True)
        if bool(args.inputs) == bool(args.manifest):
            raise ValueError(
                "Provide explicit sheet vector paths or --manifest (not both)"
            )
        if args.manifest:
            entries = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
            if isinstance(entries, dict):
                entries = entries.get("files")
            if not isinstance(entries, list) or not entries:
                raise ValueError("Merge manifest must be a nonempty JSON array")
            paths = []
            for entry in entries:
                if isinstance(entry, str):
                    paths.append(args.manifest.parent / entry)
                elif (
                    isinstance(entry, dict)
                    and isinstance(entry.get("path"), str)
                    and isinstance(entry.get("sheet"), str)
                ):
                    paths.append(
                        SheetLayer(args.manifest.parent / entry["path"], entry["sheet"])
                    )
                else:
                    raise TypeError(
                        "Invalid merge manifest entry; expected path or {path,sheet}"
                    )
        else:
            paths = args.inputs
        report = args.report or args.output.with_suffix(".merge.json")
        if report.suffix.lower() != ".json":
            raise ValueError("Merge report must end in .json")
        if args.manifest is not None and report.resolve() == args.manifest.resolve():
            raise ValueError("Merge report would overwrite manifest")
        if report.exists() and not args.overwrite:
            raise FileExistsError(f"Merge report exists: {report}; use --overwrite")
        metrics = merge_layers(
            paths,
            args.output,
            crs=args.crs,
            deduplicate=not args.no_deduplicate,
            join_tolerance=args.join_tolerance,
            max_angle_deg=args.max_angle_deg,
            overwrite=args.overwrite,
        )
        write_report(report, metrics)
        print(
            json.dumps(
                metrics, ensure_ascii=False, indent=2, allow_nan=False, default=str
            )
        )
        print(f"Merge report: {report}")
        return 0
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


def _clip(args):
    import json

    from shapely.errors import ShapelyError
    from shapely.geometry import Polygon, shape

    from gravdigitizer.clip import clip_contours
    from gravdigitizer.pipeline import write_report

    try:
        if not args.vector.is_file():
            raise FileNotFoundError(args.vector)
        raw = json.loads(args.polygon.read_text(encoding="utf-8-sig"))
        polygon = (
            shape(raw.get("geometry", raw)) if isinstance(raw, dict) else Polygon(raw)
        )
        if (
            polygon.geom_type not in {"Polygon", "MultiPolygon"}
            or polygon.is_empty
            or not polygon.is_valid
            or polygon.area <= 0
        ):
            raise ValueError("Invalid frame polygon")
        report = args.report or args.output.with_suffix(".clip.json")
        if report.suffix.lower() != ".json":
            raise ValueError("Clip report must end in .json")
        protected = {
            args.vector.resolve(),
            args.polygon.resolve(),
            args.vector.with_suffix(".provenance.json").resolve(),
            args.output.resolve(),
            args.output.with_suffix(".provenance.json").resolve(),
        }
        if report.resolve() in protected:
            raise ValueError(
                "Clip report would overwrite an input, vector or provenance"
            )
        if report.exists():
            raise FileExistsError(
                f"Clip report exists: {report}; choose a new output/report"
            )
        if args.output.resolve() == args.polygon.resolve():
            raise ValueError("Clip output would overwrite the frame polygon")
        result = clip_contours(
            args.vector, args.output, polygon, polygon_crs=args.polygon_crs
        )
        result["polygon_file"] = str(args.polygon)
        write_report(report, result)
        print(
            json.dumps(
                {"output": str(args.output), "report": str(report)}, ensure_ascii=False
            )
        )
        return 0
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        KeyError,
        IndexError,
        ShapelyError,
    ) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


def _apply_values(args):
    from gravdigitizer.apply_values import apply_review_values
    from gravdigitizer.pipeline import write_report

    try:
        report = args.report or args.output.with_suffix(".applied_values.json")
        if report.suffix.lower() != ".json":
            raise ValueError("Apply-values report must end in .json")
        if report.exists() or report.resolve() in {
            args.vector.resolve(),
            args.review.resolve(),
            args.output.resolve(),
        }:
            raise ValueError("Apply-values report must be a new distinct file")
        result = apply_review_values(
            args.vector,
            args.review,
            args.output,
            replace_existing=args.replace_existing,
        )
        write_report(report, result)
        print(
            f"Applied {result['changed_count']} approved value(s): {args.output}. Report: {report}"
        )
        return 0
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


def _restore_gaps(args):
    from gravdigitizer.restore_gaps import apply_gap_restorations

    try:
        report = args.report or args.output.with_suffix(".gap_restored.json")
        result = apply_gap_restorations(args.plan, args.output, report)
        print(f"Restored {result['restored_count']} reviewed gap(s): {args.output}")
        return 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


def _qc(args):
    import json

    from gravdigitizer.pipeline import write_report
    from gravdigitizer.qc import audit_contours

    try:
        if not args.vector.is_file():
            raise FileNotFoundError(args.vector)
        if args.output.suffix.lower() != ".json":
            raise ValueError("QC report must end in .json")
        if args.output.resolve() in {
            args.vector.resolve(),
            args.vector.with_suffix(".provenance.json").resolve(),
        }:
            raise ValueError(
                "QC report cannot overwrite vector input or its provenance"
            )
        result = audit_contours(
            args.vector,
            short_length_m=args.short_length_m,
            long_length_m=args.long_length_m,
            near_distance_m=args.near_distance_m,
            near_length_ratio=args.near_length_ratio,
            confidence_threshold=args.confidence_threshold,
            expected_sheets=args.expect_sheet,
        )
        write_report(args.output, result)
        print(
            json.dumps(
                {
                    "feature_count": result.get("feature_count"),
                    "flag_counts": result.get("flag_counts"),
                    "missing_fields": result.get("missing_fields"),
                    "report": str(args.output),
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
        return 0
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


def _review(args):
    from gravdigitizer.pipeline import load_gcps
    from gravdigitizer.review import create_review

    try:
        if args.max_dimension < 0:
            raise ValueError("--max-dimension cannot be negative")
        path = create_review(
            args.input,
            args.output,
            mode=args.mode,
            max_dimension=args.max_dimension or None,
            existing_anchors=args.anchors,
            crs=args.crs,
            gcps=load_gcps(args.gcps) if args.gcps else None,
            world_file=args.world_file,
            overwrite=args.overwrite,
        )
        print(f"Offline review ready: {path} (open the HTML locally in your browser)")
        return 0
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


def _ocr_review(args):
    from gravdigitizer.ocr_review import create_ocr_review

    try:
        result = create_ocr_review(
            args.input, args.output, max_groups=args.max_groups,
            min_confidence=args.ocr_confidence, roi=tuple(args.roi) if args.roi else None,
            value_range=tuple(args.label_range) if args.label_range else None,
            value_step=args.label_step, value_scale=args.label_scale,
            implicit_decimal_places=args.implicit_decimal_places,
        )
        print(f"{result['anchor_count']} native-pixel provisional OCR proposals: {args.output}. No contours, masks or Z written.")
        return 0
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


def _hydro_review(args):
    from gravdigitizer.hydro_review import create_hydro_review

    try:
        result = create_hydro_review(
            args.input, args.hydro_layer, args.output, metric_crs=args.metric_crs,
            input_layer=args.input_layer, hydro_layers=args.hydro_layer_name,
            hydro_source_crs=args.hydro_source_crs, min_run_m=args.min_run_m,
        )
        print(f"{result['interval_count']} hydrographic interval review suggestions in {args.output}. No parent or Z changed.")
        return 0
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "inspect":
        return _inspect(args)
    if args.command == "digitize":
        return _digitize(args)
    if args.command == "review":
        return _review(args)
    if args.command == "ocr-review":
        return _ocr_review(args)
    if args.command == "hydro-review":
        return _hydro_review(args)
    if args.command == "review-candidates":
        from gravdigitizer.candidate_review import serve_review
        try:
            return serve_review(args.manifest, args.session, args.draft_output, open_browser=not args.no_browser)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
            print(f"Review not started: {error}", file=sys.stderr)
            return 2
    if args.command == "merge":
        return _merge(args)
    if args.command == "qc":
        return _qc(args)
    if args.command == "clip":
        return _clip(args)
    if args.command == "apply-values":
        return _apply_values(args)
    if args.command == "apply-gap-restorations":
        return _restore_gaps(args)
    return _evaluate(args)
