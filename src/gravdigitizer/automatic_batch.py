"""Reproducible, experimental automatic drafts from completed semantic reports.

This wrapper does not certify candidate geometry. No reference or manual input,
implicit calibration, reprojection, clipping, joining, or deduplication.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import geopandas as gpd
import numpy as np
from pyproj import CRS, network

from gravdigitizer.apply_values import layer_fingerprint
from gravdigitizer.hydro_overlay import _metric_crs
from gravdigitizer.merge import SheetLayer, merge_layers
from gravdigitizer.profile_review import (
    _candidate_paths,
    _native_raster,
    _paths_and_report,
)
from gravdigitizer.restore_gaps import file_hash, raster_sidecar_hashes

REQUIRED = {"raw", "report", "main", "review", "unmasked", "values", "gap", "textmask"}
VECTOR_KEYS = {"main", "review", "unmasked"}
FIELDS = {"Id", "Z_mGal", "Conf", "LConf", "Source", "Method", "geometry"}
CALIBRATION = "negative_decimal1_step0.5_zero"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=pairs)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())


def digest(value):
    require(
        isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value),
        "Expected lower-case SHA-256",
    )
    return value


def local_path(root, value, *, recorded=False):
    require(isinstance(value, str) and value, "Expected local relative path")
    path = Path(value)
    if not recorded:
        require(
            not path.is_absolute() and ".." not in path.parts,
            "Manifest paths must be relative and cannot contain '..'",
        )
    path = root / path
    require(path.resolve().is_relative_to(root), "Path escapes manifest root")
    # Resolve components lexically, without following a symlink.
    for part in [path, *path.parents]:
        if part == root:
            break
        require(not part.is_symlink(), "Symlinks prohibited")
    require(path.is_file(), f"Missing input: {value}")
    return path.resolve()


def checksum_tree(directory):
    require(directory.is_dir() and not directory.is_symlink(), "Invalid checkpoint")
    result = {}
    for p in sorted(directory.rglob("*")):
        require(not p.is_symlink(), "Symlink in checkpoint")
        if p.is_file():
            result[p.relative_to(directory).as_posix()] = file_hash(p)
    return result


def code_policy():
    modules = {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")}
    versions = {}
    for name in (
        "gravdigitizer",
        "geopandas",
        "pyogrio",
        "shapely",
        "numpy",
        "pandas",
        "scipy",
        "scikit-image",
        "affine",
        "opencv-python",
        "rasterio",
        "pyproj",
        "pytesseract",
        "Pillow",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    tesseract = shutil.which("tesseract")
    return {
        "code": modules,
        "dependencies": versions,
        "python": sys.version,
        "tesseract_binary_sha256": file_hash(tesseract) if tesseract else None,
        "tessdata_prefix": os.environ.get("TESSDATA_PREFIX"),
    }


def manifest_sheets(root, document):
    require(
        set(document) == {"schema", "merge_crs", "sheets"}
        and document["schema"] == 1
        and isinstance(document["sheets"], list)
        and document["sheets"],
        "Invalid manifest schema",
    )
    crs = _metric_crs(document["merge_crs"])
    require(
        crs.is_projected
        and all(abs(a.unit_conversion_factor - 1) < 1e-9 for a in crs.axis_info[:2]),
        "Merge CRS must be projected metres",
    )
    items, used_ids, used_paths, used_inodes = [], set(), set(), set()
    for item in document["sheets"]:
        require(
            set(item)
            == {
                "sheet",
                "disposition",
                "calibration",
                "profile_review",
                "paths",
                "sha256",
                "sidecars",
            },
            "Invalid sheet fields",
        )
        name = item["sheet"]
        require(
            isinstance(name, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name)
            and name.casefold() not in used_ids,
            "Unsafe or duplicate sheet ID",
        )
        used_ids.add(name.casefold())
        require(
            item["disposition"] in {"merge", "pixel_only", "conflicting"}
            and item["calibration"] in {None, CALIBRATION}
            and type(item["profile_review"]) is bool,
            "Invalid sheet policy",
        )
        require(
            item["disposition"] == "merge"
            or (item["calibration"] is None and not item["profile_review"]),
            "Unsafe sheets cannot request automatic OCR or profile inference",
        )
        keys = set(item["paths"])
        require(
            keys in (REQUIRED, REQUIRED | {"gcps"}) and set(item["sha256"]) == keys,
            "Incomplete or unknown artifact set",
        )
        paths = {key: local_path(root, val) for key, val in item["paths"].items()}
        require(
            len(set(paths.values())) == len(paths)
            and not set(paths.values()) & used_paths,
            "Duplicate input path",
        )
        used_paths.update(paths.values())
        inodes = {(p.stat().st_dev, p.stat().st_ino) for p in paths.values()}
        require(
            len(inodes) == len(paths) and not inodes & used_inodes,
            "Duplicate physical input file",
        )
        used_inodes.update(inodes)
        for sha in item["sha256"].values():
            digest(sha)
        require(isinstance(item["sidecars"], dict), "Explicit sidecar hashes required")
        for side, sha in item["sidecars"].items():
            require(Path(side).name == side, "Sidecar key must be basename")
            digest(sha)
        items.append((item, paths))
    return crs, items


def verify_hashes(item, paths):
    for kind, path in paths.items():
        require(
            path.is_file()
            and not path.is_symlink()
            and path.resolve() == path
            and file_hash(path) == item["sha256"][kind],
            f"Stale or changed {kind}: {item['sheet']}",
        )
    for path in paths["raw"].parent.iterdir():
        if (
            path.stem.casefold() == paths["raw"].stem.casefold()
            or path.name.casefold().startswith(paths["raw"].name.casefold() + ".")
        ) and path.is_symlink():
            raise ValueError("Symlink raster sidecar prohibited")
    require(
        raster_sidecar_hashes(paths["raw"]) == item["sidecars"],
        "Raster sidecars changed",
    )
    require(
        paths["raw"].suffix.casefold() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"},
        "Expected local raster",
    )
    with paths["raw"].open("rb") as handle:
        require(
            handle.read(8).startswith(
                (
                    b"II*\x00",
                    b"MM\x00*",
                    b"II+\x00",
                    b"MM\x00+",
                    b"\x89PNG\r\n\x1a\n",
                    b"\xff\xd8",
                )
            ),
            "Expected actual local raster bytes",
        )
    for key in VECTOR_KEYS:
        path = paths[key]
        require(
            path.suffix.casefold() == ".gpkg"
            and not any(
                Path(str(path) + suffix).exists()
                or Path(str(path) + suffix).is_symlink()
                for suffix in ("-wal", "-shm", "-journal")
            ),
            "Closed local GeoPackage required",
        )
        with path.open("rb") as handle:
            require(handle.read(16) == b"SQLite format 3\x00", "Invalid GeoPackage")


def frame_for(path, method):
    require(len(gpd.list_layers(path)) == 1, "Expected exactly one vector layer")
    frame = gpd.read_file(path)
    require(
        set(frame.columns) == FIELDS
        and frame.Id.is_unique
        and all(
            not isinstance(i, (bool, np.bool_))
            and isinstance(i, (int, np.integer))
            and i > 0
            for i in frame.Id
        )
        and frame.Z_mGal.isna().all()
        and (frame.LConf.isna() | (frame.LConf == 0)).all()
        and all(isinstance(v, str) and v for v in frame.Source)
        and all(v == method for v in frame.Method)
        and all(np.isnan(v) or np.isfinite(v) and 0 <= v <= 1 for v in frame.Conf),
        "Not an original all-null automatic layer",
    )
    require(
        all(
            g is not None
            and g.geom_type == "LineString"
            and not g.is_empty
            and g.is_valid
            and not g.has_z
            and g.length > 0
            and np.asarray(g.coords).shape[1] == 2
            and np.isfinite(np.asarray(g.coords)).all()
            for g in frame.geometry
        ),
        "Expected finite valid 2D LineStrings",
    )
    return frame


def checked_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        require(
            reader.fieldnames is not None
            and required <= set(reader.fieldnames)
            and len(reader.fieldnames) == len(set(reader.fieldnames)),
            "CSV missing or duplicate header",
        )
        rows = list(reader)
        require(
            all(
                None not in row and all(v is not None for v in row.values())
                for row in rows
            ),
            "CSV row has missing or surplus cells",
        )
        return rows


def validate_source(root, item, paths, crs):
    verify_hashes(item, paths)
    document = read_json(paths["report"])
    require(
        isinstance(document.get("maps"), list) and len(document["maps"]) == 1,
        "Expected one completed map report",
    )
    m = document["maps"][0]
    require(
        m.get("status") == "completed"
        and m.get("labeled_count") == 0
        and not m.get("automatic_value_draft"),
        "Nonoriginal report",
    )
    gap = m.get("gap_ocr_review") or {}
    fields = {
        "raw": m.get("input"),
        "main": m.get("output"),
        "review": m.get("semantic_review_layer"),
        "unmasked": m.get("unmasked_audit_layer"),
        "values": m.get("values_review_csv"),
        "gap": gap.get("csv"),
        "textmask": m.get("text_mask"),
    }
    require(
        all(
            isinstance(v, str) and Path(v).name == paths[k].name
            for k, v in fields.items()
        ),
        "Report artifact mismatch",
    )
    require(gap.get("status") == "completed", "Missing completed gap evidence")
    fp = {k: layer_fingerprint(paths[k]) for k in VECTOR_KEYS}
    require(
        m.get("source_fingerprints") == {k: fp[k] for k in ("main", "review")}
        and gap.get("unmasked_fingerprint") == fp["unmasked"],
        "Vector fingerprints mismatch",
    )
    if m.get("gcp_input_count"):
        require(
            "gcps" in paths
            and local_path(root, m.get("gcp_input_source"), recorded=True)
            == paths["gcps"],
            "Exact explicit saved GCP path required",
        )
        recorded = m.get("gcp_input_sha256")
        require(
            recorded is None or recorded == item["sha256"]["gcps"],
            "GCP report hash mismatch",
        )
    else:
        require(
            "gcps" not in paths and m.get("gcp_input_source") is None,
            "Unexpected external controls",
        )
    frames = {
        k: frame_for(paths[k], method)
        for k, method in (
            ("main", "unassigned"),
            ("review", "semantic_review"),
            ("unmasked", "unmasked_audit"),
        )
    }
    main = frames["main"]
    require(
        all(all(v == paths["raw"].name for v in f.Source) for f in frames.values()),
        "Source raster name mismatch",
    )
    require(all(f.crs == main.crs for f in frames.values()), "Source CRS mismatch")
    if item["disposition"] == "merge":
        require(
            m.get("coordinate_space") == "world"
            and m.get("georef_status") == "georeferenced"
            and m.get("georef_approximate") is False
            and main.crs is not None
            and CRS.from_user_input(main.crs) == crs
            and CRS.from_user_input(m["output_crs"]) == crs,
            "Merge requires explicit verified identical projected CRS",
        )
        # Independently reproduce native affine and controls for every merged
        # source, even when both optional inference stages are disabled.
        bound, saved_report, before, external = _paths_and_report(
            paths["main"],
            paths["report"],
            paths["raw"],
            item["sha256"]["raw"],
            item["sha256"]["report"],
            paths.get("gcps"),
            item["sha256"].get("gcps"),
        )
        raster, saved, _error = _native_raster(bound, saved_report, before, external)
        del raster
        _candidate_paths(bound, saved_report, before, saved)
    elif item["disposition"] == "pixel_only":
        require(
            m.get("coordinate_space") == "pixel_centers_x_col_y_row"
            and m.get("output_crs") is None
            and (
                main.crs is None
                or CRS.from_user_input(main.crs).name.lower().startswith("undefined")
            ),
            "Pixel-only disposition does not match report",
        )
    rows = m.get("semantic_classifications") or []
    expected = {
        (r["layer"], str(r["Id"])): str(r["candidate_index"])
        for r in rows
        if r.get("layer") in {"main", "review"}
    }
    require(
        set(expected) == {(k, str(i)) for k in ("main", "review") for i in frames[k].Id}
        and len(expected)
        == len([r for r in rows if r.get("layer") in {"main", "review"}]),
        "Report IDs mismatch",
    )
    actual = set()
    for row in checked_rows(
        paths["values"],
        {
            "layer",
            "Id",
            "candidate_index",
            "source_fingerprint",
            "approved",
            "approved_value",
            "Z_mGal",
            "Z_method",
        },
    ):
        key = row["layer"], row["Id"]
        require(
            key in expected
            and key not in actual
            and row["candidate_index"] == expected[key]
            and row["source_fingerprint"] == fp[key[0]]
            and row["approved"].strip().casefold() in {"", "false", "0", "no"}
            and not row["approved_value"].strip()
            and not row["Z_mGal"].strip()
            and row["Z_method"].strip().casefold()
            in ({"unassigned"} if key[0] == "main" else {"", "unassigned"}),
            "Stale or manual values evidence",
        )
        actual.add(key)
    require(actual == set(expected), "Missing values CSV rows")
    entries = checked_rows(
        paths["gap"],
        {
            "proposal_index",
            "source_raster",
            "unmasked_fingerprint",
            "status",
            "unmasked_path_index_a",
            "unmasked_path_index_b",
            "endpoint_a_px",
            "endpoint_b_px",
            "readings_json",
        },
    )
    proposals = gap.get("proposals", [])
    require(
        len(entries) == len(proposals)
        and all(
            int(row["proposal_index"]) == i
            and row["source_raster"] == paths["raw"].name
            and row["unmasked_fingerprint"] == fp["unmasked"]
            and row["status"] == proposals[i]["status"]
            and [int(row["unmasked_path_index_a"]), int(row["unmasked_path_index_b"])]
            == proposals[i]["path_indices"]
            and [json.loads(row["endpoint_a_px"]), json.loads(row["endpoint_b_px"])]
            == proposals[i]["endpoints"]
            and json.loads(row["readings_json"]) == proposals[i].get("readings", [])
            for i, row in enumerate(entries)
        ),
        "Gap CSV mismatch",
    )
    verify_hashes(item, paths)
    return main, fp


def closed_vector(path):
    require(
        path.is_file()
        and not path.is_symlink()
        and path.suffix.casefold() == ".gpkg"
        and not any(
            Path(str(path) + suffix).exists() or Path(str(path) + suffix).is_symlink()
            for suffix in ("-wal", "-shm", "-journal")
        ),
        "Closed local GeoPackage required",
    )
    with path.open("rb") as handle:
        require(handle.read(16) == b"SQLite format 3\x00", "Invalid output GeoPackage")
    require(len(gpd.list_layers(path)) == 1, "Expected exactly one output vector layer")
    return gpd.read_file(path)


def verify_result(source, destination, calibrated):
    got = closed_vector(destination)
    require(
        set(got.columns) == FIELDS
        and got.crs == source.crs
        and list(got.Id) == list(source.Id)
        and list(got.geometry.to_wkb()) == list(source.geometry.to_wkb()),
        "Output geometry, CRS or IDs changed",
    )
    for col in ("Conf", "Source"):
        require(got[col].equals(source[col]), "Output attribute changed")
    for old, row in zip(source.itertuples(), got.itertuples()):
        if np.isnan(row.Z_mGal):
            require(
                row.Method == "unassigned"
                and (
                    row.LConf == old.LConf
                    or np.isnan(row.LConf)
                    and np.isnan(old.LConf)
                ),
                "Unknown value provenance changed",
            )
        else:
            require(
                calibrated
                and row.Method == "auto_ocr_draft"
                and np.isfinite(row.Z_mGal)
                and row.Z_mGal <= 0
                and row.Z_mGal * 2 == round(row.Z_mGal * 2)
                and np.isfinite(row.LConf)
                and 0 <= row.LConf <= 1,
                "Unapproved or invalid automatic value",
            )
    return got


def trusted_command(module):
    require(module in {"auto_values", "profile_review"}, "Unknown optional module")
    # -I drops job-root, user site and PYTHONPATH even on Python 3.10.
    # Only the already loaded package's trusted parent is inserted explicitly.
    code = (
        "import sys; sys.path.insert(0,sys.argv.pop(1)); from gravdigitizer."
        + module
        + " import main; main()"
    )
    return [
        sys.executable,
        "-I",
        "-c",
        code,
        str(Path(__file__).resolve().parent.parent),
    ]


def run_optional(root, item, paths, stage):
    common = [
        "--main",
        str(paths["main"]),
        "--report",
        str(paths["report"]),
        "--raw",
        str(paths["raw"]),
        "--expected-raw-sha256",
        item["sha256"]["raw"],
        "--expected-report-sha256",
        item["sha256"]["report"],
    ]
    if item["calibration"]:
        args = [*trusted_command("auto_values"), *common]
        for name in ("review", "unmasked", "values", "gap", "textmask"):
            args.extend(["--" + name, str(paths[name])])
        args += [
            "--output",
            str(stage / "main.gpkg"),
            "--output-report",
            str(stage / "auto_values.json"),
            "--confirm-current-series-calibration",
        ]
        subprocess.run(
            args,
            cwd=root,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
            check=True,
        )
    else:
        shutil.copyfile(paths["main"], stage / "main.gpkg")
    if item["profile_review"]:
        args = [
            *trusted_command("profile_review"),
            *common,
            "--output",
            str(stage / "profile_review.json"),
        ]
        if "gcps" in paths:
            args += [
                "--gcps",
                str(paths["gcps"]),
                "--expected-gcps-sha256",
                item["sha256"]["gcps"],
            ]
        subprocess.run(
            args,
            cwd=root,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
            check=True,
        )


def verify_optional_reports(directory, item, paths, fp, got):
    names = (
        {"main.gpkg"}
        | ({"auto_values.json"} if item["calibration"] else set())
        | ({"profile_review.json"} if item["profile_review"] else set())
    )
    require(
        {p.name for p in directory.iterdir()} in (names, names | {"done.json"}),
        "Unexpected sheet artifacts",
    )
    if item["calibration"]:
        from gravdigitizer.auto_values import CONFIG

        report = read_json(directory / "auto_values.json")
        m = report["maps"][0]
        draft = m["automatic_value_draft"]
        require(
            draft.get("experimental") is True
            and draft.get("scientific_certification") is False
            and draft.get("method") == "auto_ocr_draft"
            and draft.get("calibration") == CONFIG
            and draft["output_fingerprint"]
            == layer_fingerprint(directory / "main.gpkg")
            and draft["source_bindings"]
            == {
                **{
                    k: fp[k] if k in VECTOR_KEYS else "sha256:" + item["sha256"][k]
                    for k in paths
                },
                "raster_sidecars": item["sidecars"],
            },
            "Automatic report binding mismatch",
        )
        records = draft["feature_records"]
        require(
            len({r["Id"] for r in records}) == len(records)
            and all(type(r["Id"]) is int and r["Id"] in set(got.Id) for r in records),
            "Draft record IDs mismatch",
        )
        values = {r["Id"]: r["value"] for r in records if r["value"] is not None}
        require(
            values
            == dict(
                zip(
                    got.loc[got.Z_mGal.notna(), "Id"],
                    got.loc[got.Z_mGal.notna(), "Z_mGal"],
                )
            )
            and m["labeled_count"] == len(values)
            and draft["tier_counts"]
            == dict(Counter(r["tier"] for r in records if r["value"] is not None))
            and all(
                r["tier"] in {"independent_optical", "rapid_draft_095"}
                for r in records
                if r["value"] is not None
            )
            and {r["Id"]: r["confidence"] for r in records if r["value"] is not None}
            == dict(
                zip(
                    got.loc[got.Z_mGal.notna(), "Id"],
                    got.loc[got.Z_mGal.notna(), "LConf"],
                )
            ),
            "Draft report/value mismatch",
        )
    else:
        require(
            file_hash(directory / "main.gpkg") == item["sha256"]["main"],
            "Uncalibrated source copy changed",
        )
    if item["profile_review"]:
        audit = read_json(directory / "profile_review.json")
        require(
            audit.get("status") == "completed"
            and audit.get("review_only") is True
            and audit["source_fingerprints"]
            == {
                "main": fp["main"],
                "raw": item["sha256"]["raw"],
                "report": item["sha256"]["report"],
                "raster_sidecars": item["sidecars"],
                **({"gcps": item["sha256"]["gcps"]} if "gcps" in paths else {}),
            },
            "Profile audit binding mismatch",
        )


def sheet_stage(root, output, item, paths, crs, policy):
    source, fp = validate_source(root, item, paths, crs)
    destination = output / item["sheet"]
    binding = {"input": item, "policy": policy, "source_fingerprints": fp}
    if destination.exists():
        require(
            destination.is_dir()
            and not destination.is_symlink()
            and (destination / "done.json").is_file()
            and not (destination / "done.json").is_symlink(),
            "Invalid existing sheet",
        )
        done = read_json(destination / "done.json")
        hashes = checksum_tree(destination)
        hashes.pop("done.json")
        require(
            done["binding"] == binding
            and hashes == done["outputs"]
            and done["disposition"] == item["disposition"],
            "Stale sheet checkpoint",
        )
        got = verify_result(
            source, destination / "main.gpkg", bool(item["calibration"])
        )
        require(
            done["features"] == len(got)
            and done["labeled"] == int(got.Z_mGal.notna().sum()),
            "Stale checkpoint counts",
        )
        verify_optional_reports(destination, item, paths, fp, got)
        return done
    with tempfile.TemporaryDirectory(prefix=".sheet-", dir=output) as temp:
        stage = Path(temp) / "publish"
        stage.mkdir()
        run_optional(root, item, paths, stage)
        got = verify_result(source, stage / "main.gpkg", bool(item["calibration"]))
        verify_hashes(item, paths)
        require(code_policy() == policy, "Policy changed during sheet")
        verify_optional_reports(stage, item, paths, fp, got)
        if item["calibration"]:
            report = read_json(stage / "auto_values.json")
            m = report["maps"][0]
            m["output"] = m["output_requested"] = str(destination / "main.gpkg")
            (stage / "auto_values.json").unlink()
            write_json(stage / "auto_values.json", report)
        done = {
            "binding": binding,
            "outputs": checksum_tree(stage),
            "features": len(got),
            "labeled": int(got.Z_mGal.notna().sum()),
            "disposition": item["disposition"],
            "source_paths": {k: str(v) for k, v in paths.items()},
        }
        write_json(stage / "done.json", done)
        require(not destination.exists(), "Sheet output collision")
        stage.rename(destination)
        return done


def verify_mosaic(directory, output, eligible, crs):
    names = {"main.gpkg", "main.provenance.json"}
    require(
        {p.name for p in directory.iterdir()} in (names, names | {"merge.json"}),
        "Unexpected mosaic artifacts",
    )
    got = closed_vector(directory / "main.gpkg")
    provenance = read_json(directory / "main.provenance.json")
    expected = [
        (s, row)
        for s in eligible
        for row in closed_vector(output / s / "main.gpkg").itertuples()
    ]
    require(
        set(got.columns) == FIELDS | {"Sheet", "Origin", "ProvCount", "Provenance"}
        and len(got) == len(provenance) == len(expected)
        and list(got.Id) == list(range(1, len(got) + 1))
        and CRS.from_user_input(got.crs) == crs,
        "Merged lineage/count/CRS changed",
    )
    for (sheet, source), row, origins in zip(expected, got.itertuples(), provenance):
        expected_origin = {
            "sheet": sheet,
            "vector": "main.gpkg",
            "id": str(source.Id),
            "source": source.Source,
            "method": source.Method,
            "confidence": None if np.isnan(source.Conf) else float(source.Conf),
            "label_confidence": None if np.isnan(source.LConf) else float(source.LConf),
            "value_mgal": None if np.isnan(source.Z_mGal) else float(source.Z_mGal),
        }
        require(
            origins["output_id"] == row.Id
            and origins["origins"] == [expected_origin]
            and row.Sheet == sheet
            and row.Origin == "main.gpkg"
            and row.ProvCount == 1
            and row.Provenance == str(row.Id)
            and row.geometry.wkb == source.geometry.wkb
            and row.Method == source.Method
            and row.Source == source.Source
            and (
                row.Z_mGal == source.Z_mGal
                or np.isnan(row.Z_mGal)
                and np.isnan(source.Z_mGal)
            )
            and (
                row.Conf == source.Conf or np.isnan(row.Conf) and np.isnan(source.Conf)
            )
            and (
                row.LConf == source.LConf
                or np.isnan(row.LConf)
                and np.isnan(source.LConf)
            ),
            "Merged feature lost original geometry/value/lineage",
        )


def merged_stage(output, items, crs):
    eligible = [item["sheet"] for item, _ in items if item["disposition"] == "merge"]
    if not eligible:
        return None
    destination = output / "mosaic"
    with tempfile.TemporaryDirectory(prefix=".merge-", dir=output) as temp:
        stage = Path(temp) / "publish"
        stage.mkdir()
        layers = [SheetLayer(output / s / "main.gpkg", s) for s in eligible]
        result = merge_layers(
            layers, stage / "main.gpkg", crs=crs, deduplicate=False, join_tolerance=0
        )
        verify_mosaic(stage, output, eligible, crs)
        result["output"] = str(destination / "main.gpkg")
        result["provenance_file"] = str(
            destination / Path(result["provenance_file"]).name
        )
        write_json(stage / "merge.json", result)
        require(not destination.exists(), "Mosaic output collision")
        stage.rename(destination)
    return checksum_tree(destination)


def run_batch(manifest, output, *, resume=False):
    require(not network.is_network_enabled(), "Offline PROJ only")
    manifest = Path(manifest).absolute()
    require(
        manifest.is_file() and manifest.resolve() == manifest,
        "Local nonsymlink manifest required",
    )
    root = manifest.parent.resolve()
    output = Path(output).absolute()
    require(
        output.resolve() == output
        and output.parent.is_dir()
        and output.is_relative_to(root)
        and output != root,
        "Fresh output directory inside manifest root required",
    )
    raw_hash = file_hash(manifest)
    crs, items = manifest_sheets(root, read_json(manifest))
    require(
        all(not p.is_relative_to(output) for _, paths in items for p in paths.values()),
        "Output overlaps source evidence",
    )
    require(
        all(
            item["sheet"].casefold() not in {"mosaic", "batch", "manifest", "lock"}
            for item, _ in items
        ),
        "Reserved sheet ID",
    )
    policy = code_policy()
    binding = {"manifest_sha256": raw_hash, "policy": policy}
    if resume:
        require(
            output.is_dir()
            and not (output / "manifest.json").is_symlink()
            and read_json(output / "manifest.json") == binding,
            "Resume manifest/policy mismatch",
        )
    else:
        output.mkdir()
        write_json(output / "manifest.json", binding)
    allowed = {"manifest.json", "batch.json", "mosaic"} | {
        item["sheet"] for item, _ in items
    }
    require(
        all(p.name in allowed and not p.is_symlink() for p in output.iterdir()),
        "Unexpected output/checkpoint contents; inspect incomplete output",
    )
    lock = output / "lock"
    lock.mkdir()
    try:
        # Never accept a previously complete bundle without revalidating all source/output hashes.
        completed = []
        for item, paths in items:
            done = sheet_stage(root, output, item, paths, crs, policy)
            completed.append(
                {
                    "sheet": item["sheet"],
                    "checkpoint_sha256": file_hash(
                        output / item["sheet"] / "done.json"
                    ),
                    "features": done["features"],
                    "labeled": done["labeled"],
                    "disposition": done["disposition"],
                }
            )
        require(
            file_hash(manifest) == raw_hash and code_policy() == policy,
            "Manifest or policy changed",
        )
        for item, paths in items:
            verify_hashes(item, paths)
        report = output / "batch.json"
        if report.exists():
            require(not report.is_symlink(), "Symlink completion report prohibited")
            previous = read_json(report)
            require(
                previous["binding"] == binding
                and previous["sheets"] == completed
                and previous["mosaic"]
                == (
                    checksum_tree(output / "mosaic")
                    if (output / "mosaic").exists()
                    else None
                )
                and bool(previous["mosaic"])
                == any(item["disposition"] == "merge" for item, _ in items),
                "Stale completed bundle",
            )
            if previous["mosaic"]:
                verify_mosaic(
                    output / "mosaic",
                    output,
                    [
                        item["sheet"]
                        for item, _ in items
                        if item["disposition"] == "merge"
                    ],
                    crs,
                )
            return previous
        require(
            not (output / "mosaic").exists(),
            "Incomplete mosaic; refuse collision; preserve existing artifacts",
        )
        mosaic = merged_stage(output, items, crs)
        require(
            file_hash(manifest) == raw_hash and code_policy() == policy,
            "Manifest or policy changed during merge",
        )
        for item, paths in items:
            verify_hashes(item, paths)
        result = {
            "status": "completed",
            "experimental": True,
            "scientific_certification": False,
            "binding": binding,
            "sheets": completed,
            "mosaic": mosaic,
            "note": "Original report, raw, controls, review/unmasked layers, mask and CSV remain immutable external source evidence. Candidate geometry not certified.",
        }
        with tempfile.TemporaryDirectory(dir=output) as temp:
            path = Path(temp) / "batch.json"
            write_json(path, result)
            os.link(path, report)
        return result
    finally:
        lock.rmdir()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run_batch(args.manifest, args.output, resume=args.resume)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        parser.exit(1, f"Batch incomplete: {exc}\n")
    print(json.dumps({"status": result["status"], "sheets": len(result["sheets"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
