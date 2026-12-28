"""Offline, source-bound assisted candidate review; never retrace or edit input vectors."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import os
import re
import secrets
import tempfile
import threading
import webbrowser
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import CRS, network

from gravdigitizer.apply_values import layer_fingerprint
from gravdigitizer.automatic_batch import (
    VECTOR_KEYS,
    checksum_tree,
    frame_for,
    manifest_sheets,
    read_json,
    require,
    validate_source,
    verify_hashes,
    verify_result,
)
from gravdigitizer.georef import read_original_pixels
from gravdigitizer.hydro_overlay import _operation
from gravdigitizer.profile_review import _native_raster, _paths_and_report
from gravdigitizer.restore_gaps import file_hash, geometry_hash

SCHEMA = 1
SESSION_FEEDBACK_SCHEMA = 2
EXPORT_FEEDBACK_SCHEMA = 2
FEEDBACK_SCHEMA = 1
REJECTION_CLASSES = frozenset(
    {
        "hydro_solid",
        "dashed_topo_or_hydro",
        "profile_grid",
        "text",
        "other",
        "mixed",
        "unknown",
    }
)
_FEEDBACK_UNSET = object()
STATES = {"pending", "confirmed", "rejected", "deferred"}
MODES = {
    "confirmed": "confirmed_assisted",
    "rejected": "rejected_review_only",
    "pending": "pending_review_only",
    "deferred": "pending_review_only",
}
DEVICE_NAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}
MAX_HISTORY = 100
# Historical v0.3.8/0.3.9 report schema, not a new inference policy. Reading an
# existing draft must not import optional OCR or compare to current code_policy.
HISTORICAL_CALIBRATION = {
    "implicit_decimal_places": 1,
    "unsigned_sign": -1,
    "label_step": 0.5,
    "zero_is_real": True,
    "provenance": "explicit owner-confirmed calibration, this supplied series only",
}


def _json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _hash(value):
    return hashlib.sha256(_json(value)).hexdigest()


def _strict_json(data):
    def pairs(items):
        value = {}
        for k, v in items:
            if k in value:
                raise ValueError("Duplicate JSON key")
            value[k] = v
        return value

    def bad_constant(value):
        raise ValueError("Nonfinite JSON value")

    return json.loads(
        data.decode("utf-8"), object_pairs_hook=pairs, parse_constant=bad_constant
    )


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _safe_path(path, *, existing=True, directory=False):
    path = Path(path).absolute()
    require(
        path.resolve() == path
        and not any(p.is_symlink() for p in (path, *path.parents)),
        "Symbolic links or noncanonical paths are not supported",
    )
    if existing:
        require(
            path.is_dir() if directory else path.is_file(),
            f"Missing local {'directory' if directory else 'file'}: {path.name}",
        )
    return path


def _finite_or_none(value):
    return None if pd.isna(value) else float(value)


def _same_crs(a, b):
    return (a is None and b is None) or (
        a is not None
        and b is not None
        and CRS.from_user_input(a).equals(
            CRS.from_user_input(b), ignore_axis_order=True
        )
    )


def _native_points(
    geometry,
    *,
    coordinate_space,
    affine,
    source_crs,
    vector_crs,
    width,
    height,
    world_transformer=None,
):
    xy = np.asarray(geometry.coords, dtype=np.float64)
    require(
        xy.ndim == 2 and xy.shape[1] == 2 and np.isfinite(xy).all(),
        "Invalid finite 2-D candidate coordinates",
    )
    if coordinate_space == "world":
        require(
            affine is not None and source_crs is not None and vector_crs is not None,
            "Missing native world transform",
        )
        x, y = (
            world_transformer.transform(xy[:, 0], xy[:, 1], errcheck=True)
            if world_transformer
            else (xy[:, 0], xy[:, 1])
        )
        u, v = (~affine) * (x, y)
        xy = np.c_[u - 0.5, v - 0.5]  # native pixel centres, NOT corner coordinates
    elif coordinate_space != "pixel_centers_x_col_y_row":
        raise ValueError("Unsupported coordinate space")
    require(
        np.isfinite(xy).all()
        and np.all(xy >= -1.0)
        and np.all(xy[:, 0] <= width)
        and np.all(xy[:, 1] <= height),
        "Candidate lies outside the declared native scan; do not review with a guessed alignment",
    )
    return xy.tolist()


def _historical_working_pixels(raw, report):
    """Reproduce only the saved unbound, nonrectified working-pixel raster.

    This is not a new registration or conversion to native coordinates. The
    legacy automatic vector already uses the exact working pixel-centre grid.
    Raw/report hashes are independently verified by the caller.
    """
    require(
        report.get("resampled") is True
        and report.get("rectified") is False
        and report.get("working_pixel_coordinates") is True
        and report.get("coordinate_space") == "pixel_centers_x_col_y_row"
        and report.get("georef_status") == "none"
        and report.get("georef_source") == "none"
        and report.get("georef_approximate") is False
        and all(
            k in report and report[k] is None
            for k in ("crs", "transform", "output_crs")
        )
        and report.get("gcp_input_count", 0) == 0
        and report.get("gcp_input_source") is None,
        "Only historical nonrectified, unbound working pixel coordinates are supported",
    )
    limit = report.get("requested_max_dimension")
    require(type(limit) is int and limit > 0, "Missing exact historical max_dimension")
    recorded = report.get("warnings")
    require(isinstance(recorded, list), "Missing historical resize provenance")
    pattern = re.compile(
        r"Raster resampled from ([1-9][0-9]*)×([1-9][0-9]*) to ([1-9][0-9]*)×([1-9][0-9]*); affine adjusted"
    )
    matches = [pattern.fullmatch(w) for w in recorded if isinstance(w, str)]
    matches = [m for m in matches if m is not None]
    require(len(matches) == 1, "Missing or ambiguous historical resize dimensions")
    ow, oh, w, h = map(int, matches[0].groups())
    scale = limit / max(ow, oh)
    require(
        (w, h) == (report["width"], report["height"])
        and max(ow, oh) > limit
        and max(w, h) == limit
        and (w, h) == (max(1, round(ow * scale)), max(1, round(oh * scale))),
        "Historical resize dimensions are inconsistent",
    )
    image, _, original = read_original_pixels(raw, max_dimension=limit)
    require(
        original == (ow, oh) and image.shape[:2] == (h, w),
        "Could not reproduce exact historical working raster dimensions",
    )
    return image, {
        "grid": "working_pixel_centers",
        "original_width": ow,
        "original_height": oh,
        "width": w,
        "height": h,
        "requested_max_dimension": limit,
        "geographic_crs": None,
    }


def _verify_historical_optional(directory, item, paths, fp, got):
    """Check the bound historical report schema without importing OCR/inference."""
    names = (
        {"main.gpkg", "done.json"}
        | ({"auto_values.json"} if item["calibration"] else set())
        | ({"profile_review.json"} if item["profile_review"] else set())
    )
    require(
        {p.name for p in directory.iterdir()} == names,
        "Unexpected historical draft artifacts",
    )
    draft = None
    if item["calibration"]:
        report = read_json(directory / "auto_values.json")
        require(
            isinstance(report.get("maps"), list) and len(report["maps"]) == 1,
            "Exactly one automatic draft report required",
        )
        m = report["maps"][0]
        draft = m["automatic_value_draft"]
        require(
            draft.get("experimental") is True
            and draft.get("scientific_certification") is False
            and draft.get("method") == "auto_ocr_draft"
            and draft.get("calibration") == HISTORICAL_CALIBRATION
            and draft.get("output_fingerprint")
            == layer_fingerprint(directory / "main.gpkg")
            and draft.get("source_bindings")
            == {
                **{
                    k: fp[k] if k in VECTOR_KEYS else "sha256:" + item["sha256"][k]
                    for k in paths
                },
                "raster_sidecars": item["sidecars"],
            },
            "Automatic historical report binding mismatch",
        )
        records = draft["feature_records"]
        require(
            isinstance(records, list)
            and len({r["Id"] for r in records}) == len(records)
            and all(type(r["Id"]) is int and r["Id"] in set(got.Id) for r in records),
            "Draft record IDs mismatch",
        )
        valued = [r for r in records if r["value"] is not None]
        require(
            {r["Id"]: r["value"] for r in valued}
            == dict(
                zip(
                    got.loc[got.Z_mGal.notna(), "Id"],
                    got.loc[got.Z_mGal.notna(), "Z_mGal"],
                )
            )
            and m["labeled_count"] == len(valued)
            and draft["tier_counts"] == dict(Counter(r["tier"] for r in valued))
            and all(
                type(r["value"]) in (int, float)
                and r["tier"] in {"independent_optical", "rapid_draft_095"}
                for r in valued
            )
            and {r["Id"]: r["confidence"] for r in valued}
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
            "Historical profile audit binding mismatch",
        )
    return draft


@dataclass
class Sheet:
    item: dict
    paths: dict
    frames: dict
    candidates: list
    report: dict
    width: int
    height: int
    blocked: str | None
    draft_files: dict
    binding: dict
    image: bytes | None = None
    working_grid: dict | None = None


class ReviewJob:
    """Verify existing source manifest and optional exact completed historical draft.

    No manual reference, geometry mutation or inference. Cached source images
    are native, or exact historical unbound working grids; source GeoDataFrames drive exports.
    """

    def __init__(self, manifest, draft_output=None):
        require(
            not network.is_network_enabled(),
            "Disable PROJ network access for offline review",
        )
        self.manifest = _safe_path(manifest)
        self.manifest_hash = file_hash(self.manifest)
        self.root = self.manifest.parent
        crs, items = manifest_sheets(self.root, read_json(self.manifest))
        self.draft = (
            _safe_path(draft_output, directory=True)
            if draft_output is not None
            else None
        )
        self.draft_metadata = {}
        batch, checkpoints = None, {}
        if self.draft is not None:
            bp = _safe_path(self.draft / "batch.json")
            bm = _safe_path(self.draft / "manifest.json")
            metadata = read_json(bp)
            batch = metadata.get("binding")
            require(
                metadata.get("status") == "completed"
                and metadata.get("experimental") is True
                and metadata.get("scientific_certification") is False
                and isinstance(batch, dict)
                and batch.get("manifest_sha256") == self.manifest_hash
                and read_json(bm) == batch,
                "Completed draft does not match the exact source manifest",
            )
            entries = metadata.get("sheets")
            require(
                isinstance(entries, list) and all(isinstance(e, dict) for e in entries),
                "Invalid draft sheet list",
            )
            checkpoints = {e["sheet"]: e for e in entries}
            require(
                len(checkpoints) == len(entries)
                and set(checkpoints) == {i["sheet"] for i, _ in items},
                "Draft sheet identities mismatch",
            )
            self.draft_metadata = {bp: file_hash(bp), bm: file_hash(bm)}
        self.sheets = {}
        self.candidates = {}
        for item, paths in items:
            name = item["sheet"]
            require(
                name.casefold() not in DEVICE_NAMES
                and name.casefold() not in {"exports", "manifest", "lock"},
                "Unsafe review sheet ID",
            )
            source, fp = validate_source(self.root, item, paths, crs)
            report = read_json(paths["report"])["maps"][0]
            frames = {
                "main": source,
                "review": frame_for(paths["review"], "semantic_review"),
            }
            draft_files = {}
            draft_report = None
            if self.draft is not None:
                directory = _safe_path(self.draft / name, directory=True)
                done_path = _safe_path(directory / "done.json")
                done = read_json(done_path)
                outputs = checksum_tree(directory)
                done_sha = outputs.pop("done.json")
                require(
                    done_sha == checkpoints[name]["checkpoint_sha256"]
                    and done.get("binding")
                    == {
                        "input": item,
                        "policy": batch["policy"],
                        "source_fingerprints": fp,
                    }
                    and outputs == done.get("outputs")
                    and done.get("disposition") == item["disposition"],
                    "Stale/inconsistent completed sheet checkpoint",
                )
                got = verify_result(
                    source, directory / "main.gpkg", bool(item["calibration"])
                )
                require(
                    done.get("features")
                    == checkpoints[name].get("features")
                    == len(got)
                    and done.get("labeled")
                    == checkpoints[name].get("labeled")
                    == int(got.Z_mGal.notna().sum())
                    and checkpoints[name].get("disposition") == item["disposition"],
                    "Draft checkpoint count mismatch",
                )
                draft_report = _verify_historical_optional(
                    directory, item, paths, fp, got
                )
                frames["main"] = got
                draft_files = {directory / k: v for k, v in outputs.items()}
                draft_files[done_path] = done_sha
            raw_img, affine = None, None
            working_grid = None
            width, height = report.get("width"), report.get("height")
            require(
                type(width) is int and type(height) is int and width > 0 and height > 0,
                "Invalid report dimensions",
            )
            blocked = None
            space = report.get("coordinate_space")
            if item["disposition"] == "conflicting":
                blocked = "Привязка помечена как конфликтная. Кандидаты остаются без решения; наложение не строится."
            elif (
                item["disposition"] == "pixel_only" and report.get("resampled") is True
            ):
                # Unlike world-coordinate sources, an explicitly unbound legacy
                # result may already use a smaller *working* pixel grid. The
                # original source reader reproduces that grid; do not scale or
                # geographically reinterpret the candidate coordinates.
                try:
                    require(
                        all(
                            frame.crs is None
                            or CRS.from_user_input(frame.crs)
                            .name.lower()
                            .startswith("undefined")
                            for frame in frames.values()
                        ),
                        "Pixel-only candidate unexpectedly claims a geographic CRS",
                    )
                    raw_img, working_grid = _historical_working_pixels(
                        paths["raw"], report
                    )
                    for frame in frames.values():
                        for geometry in frame.geometry:
                            _native_points(
                                geometry,
                                coordinate_space=space,
                                affine=None,
                                source_crs=None,
                                vector_crs=None,
                                width=width,
                                height=height,
                            )
                except (
                    ValueError,
                    TypeError,
                    OSError,
                    RuntimeError,
                    OverflowError,
                ) as exc:
                    raw_img, working_grid = None, None
                    blocked = (
                        "Не удалось точно воспроизвести рабочую пиксельную сетку по отчёту. Кандидаты остаются без решения. "
                        + str(exc)
                    )
            elif (
                report.get("resampled") is not False
                or report.get("rectified") is not False
                or report.get("working_pixel_coordinates") is not True
            ):
                raise ValueError(
                    f"Sheet {name}: exact native, nonrectified and nonresampled report required"
                )
            elif item["disposition"] == "merge":
                bound, r, before, external = _paths_and_report(
                    paths["main"],
                    paths["report"],
                    paths["raw"],
                    item["sha256"]["raw"],
                    item["sha256"]["report"],
                    paths.get("gcps"),
                    item["sha256"].get("gcps"),
                )
                raster, affine, _ = _native_raster(bound, r, before, external)
                raw_img = raster.image
                require(
                    all(
                        _same_crs(frame.crs, report["output_crs"])
                        for frame in frames.values()
                    ),
                    "Report/output vector CRS mismatch",
                )
            elif item["disposition"] == "pixel_only":
                require(
                    space == "pixel_centers_x_col_y_row"
                    and report.get("output_crs") is None,
                    "Pixel-only source must explicitly use native pixel centres without output CRS",
                )
                raw_img, _, original = read_original_pixels(paths["raw"])
                require(
                    original == (width, height),
                    "Pixel-only raw dimensions do not match exact report",
                )
                require(
                    all(
                        frame.crs is None
                        or CRS.from_user_input(frame.crs)
                        .name.lower()
                        .startswith("undefined")
                        for frame in frames.values()
                    ),
                    "Pixel-only candidate unexpectedly claims a geographic CRS",
                )
            else:
                raise ValueError("Unsupported source disposition")
            image = None
            image_digest = None
            if raw_img is not None:
                require(
                    raw_img.shape[:2] == (height, width),
                    "Native source dimensions mismatch",
                )
                image_digest = hashlib.sha256(
                    np.ascontiguousarray(raw_img).tobytes()
                ).hexdigest()
                buf = io.BytesIO()
                Image.fromarray(raw_img).save(buf, format="PNG")
                image = buf.getvalue()
                del raw_img
            classification = {
                (row["layer"], row["Id"]): row
                for row in report.get("semantic_classifications", [])
                if row.get("layer") in {"main", "review"}
            }
            evidence = (
                {r["Id"]: r for r in draft_report["feature_records"]}
                if draft_report
                else {}
            )
            candidates = []
            transform = None
            if not blocked and space == "world":
                transform, _ = _operation(
                    CRS.from_user_input(frames["main"].crs),
                    CRS.from_user_input(report["crs"]),
                )
            for layer in ("main", "review"):
                for row in frames[layer].itertuples(index=False):
                    idx = int(row.Id)
                    key = f"{name}/{layer}/{idx}"
                    sem = classification[layer, idx]
                    points = (
                        None
                        if blocked
                        else _native_points(
                            row.geometry,
                            coordinate_space=space,
                            affine=affine,
                            source_crs=report.get("crs"),
                            vector_crs=frames[layer].crs,
                            width=width,
                            height=height,
                            world_transformer=transform,
                        )
                    )
                    result = {
                        "key": key,
                        "sheet": name,
                        "layer": layer,
                        "id": idx,
                        "geometry_sha256": geometry_hash(row.geometry),
                        "points": points,
                        "class_name": str(sem.get("class_name", "unknown")),
                        "reasons": [str(v) for v in sem.get("reason", [])]
                        if isinstance(sem.get("reason"), list)
                        else [],
                        "class_confidence": _finite_or_none(
                            sem.get("class_confidence")
                        ),
                        "confidence": _finite_or_none(row.Conf),
                        "label_confidence": _finite_or_none(row.LConf),
                        "value": _finite_or_none(row.Z_mGal),
                        "method": str(row.Method),
                        "value_tier": str(evidence[idx].get("tier", ""))
                        if layer == "main" and idx in evidence
                        else None,
                        "blocked": bool(blocked),
                    }
                    require(key not in self.candidates, "Duplicate stable review key")
                    self.candidates[key] = result
                    candidates.append(result)
            binding = {
                "sheet": name,
                "disposition": item["disposition"],
                "sha256": item["sha256"],
                "sidecars": item["sidecars"],
                "draft_outputs": {p.name: h for p, h in sorted(draft_files.items())},
                "source_fingerprints": fp,
                "native": {
                    "coordinate_space": space,
                    "width": width,
                    "height": height,
                    "transform": list(affine)[:6] if affine is not None else None,
                    "display_rgb_sha256": image_digest,
                },
                "candidate_sha256": _hash(
                    [
                        {
                            k: c[k]
                            for k in (
                                "key",
                                "geometry_sha256",
                                "value",
                                "method",
                                "points",
                            )
                        }
                        for c in candidates
                    ]
                ),
            }
            if working_grid is not None:
                binding["native"]["working_grid"] = working_grid
            self.sheets[name] = Sheet(
                item,
                paths,
                frames,
                candidates,
                report,
                width,
                height,
                blocked,
                draft_files,
                binding,
                image,
                working_grid,
            )
            self.recheck_sheet(name)
        self.binding = {
            "manifest_sha256": self.manifest_hash,
            "draft_metadata": {
                p.name: h for p, h in sorted(self.draft_metadata.items())
            },
            "sheets": [s.binding for s in self.sheets.values()],
        }
        self.binding_hash = _hash(self.binding)
        self.recheck_all()

    def recheck_sheet(self, sheet):
        require(
            _safe_path(self.manifest) == self.manifest
            and file_hash(self.manifest) == self.manifest_hash,
            "Source manifest changed; restart with the original inputs",
        )
        s = self.sheets[sheet]
        verify_hashes(s.item, s.paths)
        for p, h in {**self.draft_metadata, **s.draft_files}.items():
            require(
                _safe_path(p) == p and file_hash(p) == h,
                "Draft artifact changed; review is stale",
            )

    def recheck_all(self):
        for name in self.sheets:
            self.recheck_sheet(name)

    def check_session_path(self, path):
        inputs = [self.manifest, *self.draft_metadata]
        for sheet in self.sheets.values():
            inputs.extend(sheet.paths.values())
            inputs.extend(sheet.draft_files)
            raw = sheet.paths["raw"]
            require(
                not (
                    path.parent == raw.parent
                    and (
                        path.stem.casefold() == raw.stem.casefold()
                        or path.name.casefold().startswith(raw.name.casefold() + ".")
                    )
                ),
                "Review session must not create a raster sidecar",
            )
        require(
            not any(p == path or p.is_relative_to(path) for p in inputs),
            "Review session overlaps source evidence",
        )
        require(
            self.draft is None or not path.is_relative_to(self.draft),
            "Review session must be outside the automatic output directory",
        )

    def public_job(self):
        return {
            "binding": self.binding_hash,
            "sheets": [
                {
                    "sheet": name,
                    "source": s.paths["raw"].name,
                    "width": s.width,
                    "height": s.height,
                    "blocked": s.blocked,
                    "coordinate_space": s.report.get("coordinate_space"),
                    "display_grid": "blocked"
                    if s.blocked
                    else "working_pixels"
                    if s.working_grid
                    else "native_pixels",
                    "working_grid": s.working_grid,
                    "count": len(s.candidates),
                }
                for name, s in self.sheets.items()
            ],
        }

    def sheet_data(self, name):
        self.recheck_sheet(name)
        s = self.sheets[name]
        return {
            "sheet": name,
            "width": s.width,
            "height": s.height,
            "source": s.paths["raw"].name,
            "coordinate_space": s.report.get("coordinate_space"),
            "display_grid": "blocked"
            if s.blocked
            else "working_pixels"
            if s.working_grid
            else "native_pixels",
            "working_grid": s.working_grid,
            "blocked": s.blocked,
            "candidates": s.candidates,
        }


class ReviewSession:
    """Exclusive session directory, atomic JSON snapshots and revision-gated edits."""

    def __init__(self, job, directory):
        self.job = job
        self.path = _safe_path(directory, existing=False, directory=True)
        job.check_session_path(self.path)
        require(
            self.path.parent.is_dir(), "Create the session's parent directory first"
        )
        if not self.path.exists():
            self.path.mkdir()
        require(
            self.path.is_dir() and not self.path.is_symlink(),
            "Review session must be a directory",
        )
        allowed = {"decisions.json", "exports", ".review-lock"}
        require(
            all(p.name in allowed and not p.is_symlink() for p in self.path.iterdir()),
            "Unexpected files in review session; use a fresh directory",
        )
        self.lock_path = self.path / ".review-lock"
        try:
            self.lock_path.mkdir()
        except FileExistsError as exc:
            raise ValueError(
                "Review session is locked; close its other instance. If it crashed, inspect the lock before removing it."
            ) from exc
        self.mutex = threading.RLock()
        self.state_path = self.path / "decisions.json"
        self.closed = False
        self.last_hash = None
        try:
            if self.state_path.exists():
                data = _safe_path(self.state_path).read_bytes()
                self.state = _strict_json(data)
                self._validate(self.state)
                self.last_hash = hashlib.sha256(data).hexdigest()
                self._external_unchanged()
            else:
                require(
                    not (self.path / "exports").exists(),
                    "Orphan export directory: choose a new session",
                )
                self.state = {
                    "schema": SCHEMA,
                    "mode": "assisted_review_only",
                    "binding": job.binding,
                    "binding_sha256": job.binding_hash,
                    "revision": 0,
                    "decisions": {},
                    "history": [],
                }
                self._save(self.state)
        except BaseException:
            self.close()
            raise

    def close(self):
        with getattr(self, "mutex", threading.RLock()):
            if not self.closed:
                self.closed = True
                self.lock_path.rmdir()

    def _record_ok(self, key, record, *, schema, revision):
        c = self.job.candidates.get(key)
        require(
            c is not None and not c["blocked"], "Unknown or blocked review candidate"
        )
        base = {"state", "geometry_sha256", "value_verified", "updated_utc"}
        extended = base | {"rejection_class", "feedback_revision"}
        require(
            isinstance(record, dict)
            and (
                set(record) == base
                or (schema == SESSION_FEEDBACK_SCHEMA and set(record) == extended)
            )
            and type(record["state"]) is str
            and record["state"] in STATES - {"pending"}
            and record["geometry_sha256"] == c["geometry_sha256"]
            and type(record["value_verified"]) is bool
            and isinstance(record["updated_utc"], str)
            and len(record["updated_utc"]) <= 64
            and (
                not record["value_verified"]
                or (record["state"] == "confirmed" and c["value"] is not None)
            ),
            "Invalid or stale review decision/value verification",
        )
        if set(record) == extended:
            require(
                record["state"] == "rejected"
                and type(record["rejection_class"]) is str
                and record["rejection_class"] in REJECTION_CLASSES
                and type(record["feedback_revision"]) is int
                and 0 < record["feedback_revision"] <= revision,
                "Invalid or stale whole-candidate rejection feedback",
            )

    def _validate(self, state):
        require(
            isinstance(state, dict)
            and set(state)
            == {
                "schema",
                "mode",
                "binding",
                "binding_sha256",
                "revision",
                "decisions",
                "history",
            }
            and type(state["schema"]) is int
            and state["schema"] in {SCHEMA, SESSION_FEEDBACK_SCHEMA}
            and state["mode"] == "assisted_review_only"
            and state["binding"] == self.job.binding
            and state["binding_sha256"] == self.job.binding_hash
            and type(state["revision"]) is int
            and state["revision"] >= 0
            and isinstance(state["decisions"], dict)
            and isinstance(state["history"], list)
            and len(state["history"]) <= min(MAX_HISTORY, state["revision"]),
            "Stale or invalid review session/source binding",
        )
        for key, record in state["decisions"].items():
            self._record_ok(
                key, record, schema=state["schema"], revision=state["revision"]
            )
        reverse = dict(state["decisions"])
        for event in reversed(state["history"]):
            require(
                isinstance(event, dict)
                and set(event) == {"key", "before", "after"}
                and event["key"] in self.job.candidates,
                "Invalid review undo history",
            )
            key = event["key"]
            for record in (event["before"], event["after"]):
                if record is not None:
                    self._record_ok(
                        key, record, schema=state["schema"], revision=state["revision"]
                    )
            require(
                not self.job.candidates[key]["blocked"]
                and event["before"] != event["after"]
                and reverse.get(key) == event["after"],
                "Inconsistent review undo history",
            )
            if event["before"] is None:
                reverse.pop(key, None)
            else:
                reverse[key] = event["before"]

    def _external_unchanged(self):
        require(
            not self.closed and not self.state_path.is_symlink(),
            "Review session is closed or unsafe",
        )
        require(
            (self.last_hash is None and not self.state_path.exists())
            or (
                self.last_hash is not None
                and self.state_path.is_file()
                and file_hash(self.state_path) == self.last_hash
            ),
            "Decision file changed externally; restart and inspect it",
        )

    def _save(self, state):
        self._validate(state)
        self._external_unchanged()
        fd, name = tempfile.mkstemp(prefix=".decision-", suffix=".tmp", dir=self.path)
        tmp = Path(name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(_json(state))
                handle.flush()
                os.fsync(handle.fileno())
            self._external_unchanged()
            if self.last_hash is None:
                os.link(tmp, self.state_path)  # exclusive first publication
            else:
                os.replace(tmp, self.state_path)  # atomic same-directory snapshot
            self.last_hash = file_hash(self.state_path)
            self.state = state
        finally:
            tmp.unlink(missing_ok=True)

    def public_state(self):
        with self.mutex:
            self._external_unchanged()
            return {
                "revision": self.state["revision"],
                "decisions": self.state["decisions"],
                "can_undo": bool(self.state["history"]),
            }

    def _revision(self, revision):
        self._external_unchanged()
        require(
            type(revision) is int and revision == self.state["revision"],
            "Stale browser revision; reload before editing",
        )

    def decide(
        self, *, revision, key, state, value_verified, rejection_class=_FEEDBACK_UNSET
    ):
        with self.mutex:
            self._revision(revision)
            require(
                isinstance(key, str)
                and key in self.job.candidates
                and type(state) is str
                and state in STATES
                and type(value_verified) is bool,
                "Invalid review action",
            )
            candidate = self.job.candidates[key]
            require(not candidate["blocked"], "Blocked source cannot be reviewed")
            require(
                not value_verified
                or (state == "confirmed" and candidate["value"] is not None),
                "Only confirm an existing non-null value explicitly",
            )
            self.job.recheck_sheet(candidate["sheet"])
            before = self.state["decisions"].get(key)
            prior_class = before.get("rejection_class") if before else None
            if rejection_class is _FEEDBACK_UNSET:
                rejection_class = prior_class if state == "rejected" else None
            require(
                rejection_class is None
                or (
                    state == "rejected"
                    and type(rejection_class) is str
                    and rejection_class in REJECTION_CLASSES
                ),
                "Only rejected candidates may have optional rejection feedback from the fixed list",
            )
            if (before is None and state == "pending") or (
                before is not None
                and before["state"] == state
                and before["value_verified"] == value_verified
                and prior_class == rejection_class
            ):
                return self.public_state()
            after = (
                None
                if state == "pending"
                else {
                    "state": state,
                    "geometry_sha256": candidate["geometry_sha256"],
                    "value_verified": value_verified,
                    "updated_utc": _now(),
                }
            )
            if rejection_class is not None:
                after.update(
                    rejection_class=rejection_class, feedback_revision=revision + 1
                )
            decisions = dict(self.state["decisions"])
            if after is None:
                decisions.pop(key, None)
            else:
                decisions[key] = after
            history = (
                self.state["history"] + [{"key": key, "before": before, "after": after}]
            )[-MAX_HISTORY:]
            self._save(
                {
                    **self.state,
                    "schema": SESSION_FEEDBACK_SCHEMA
                    if rejection_class is not None
                    else self.state["schema"],
                    "decisions": decisions,
                    "history": history,
                    "revision": revision + 1,
                }
            )
            return self.public_state()

    def undo(self, *, revision):
        with self.mutex:
            self._revision(revision)
            if not self.state["history"]:
                return self.public_state()
            event = self.state["history"][-1]
            key = event["key"]
            self.job.recheck_sheet(self.job.candidates[key]["sheet"])
            decisions = dict(self.state["decisions"])
            if event["before"] is None:
                decisions.pop(key, None)
            else:
                decisions[key] = event["before"]
            self._save(
                {
                    **self.state,
                    "decisions": decisions,
                    "history": self.state["history"][:-1],
                    "revision": revision + 1,
                }
            )
            return {**self.public_state(), "changed_key": key}

    def export(self, *, revision):
        with self.mutex:
            self._revision(revision)
            self.job.recheck_all()
            exports = self.path / "exports"
            if not exports.exists():
                exports.mkdir()
            require(
                exports.is_dir() and not exports.is_symlink(),
                "Unsafe review export directory",
            )
            snapshot = self.state
            name = dt.datetime.now(dt.timezone.utc).strftime(
                "review-assisted-%Y%m%dT%H%M%SZ-"
            ) + secrets.token_hex(4)
            final = exports / name
            with tempfile.TemporaryDirectory(
                prefix=".review-export-", dir=exports
            ) as tmp:
                stage = Path(tmp) / "publish"
                stage.mkdir()
                summary = _write_export(self.job, snapshot, stage)
                self.job.recheck_all()
                self._external_unchanged()
                require(
                    not final.exists() and not final.is_symlink(),
                    "Review export collision",
                )
                stage.rename(final)
            return {
                "directory": f"exports/{name}",
                "counts": summary,
                "revision": revision,
            }


def _cell_equal(a, b):
    return (pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and a == b)


def _write_feedback(job, state, stage):
    """Export only current rejected whole-candidate operator feedback; never pixel labels."""
    fields = (
        "key",
        "sheet",
        "layer",
        "id",
        "geometry_sha256",
        "decision_state",
        "rejection_class",
        "feedback_revision",
        "review_revision",
        "manifest_sha256",
        "binding_sha256",
        "state_sha256",
        "raw_sha256",
        "report_sha256",
        "original_vector_sha256",
        "active_vector_sha256",
        "label_scope",
        "pixel_truth",
        "automatic_training_allowed",
        "future_independent_validation_candidate",
        "feedback_status",
    )
    state_hash = _hash(state)
    records = []
    for key, decision in sorted(state["decisions"].items()):
        if decision["state"] != "rejected":
            continue
        c = job.candidates[key]
        sheet = job.sheets[c["sheet"]]
        hashes = sheet.binding["sha256"]
        original = hashes[c["layer"]]
        active = (
            sheet.binding["draft_outputs"].get("main.gpkg", original)
            if c["layer"] == "main"
            else original
        )
        label = decision.get("rejection_class")
        concrete = label is not None and label not in {"mixed", "unknown"}
        records.append(
            dict(
                zip(
                    fields,
                    (
                        key,
                        c["sheet"],
                        c["layer"],
                        c["id"],
                        c["geometry_sha256"],
                        "rejected",
                        label,
                        decision.get("feedback_revision"),
                        state["revision"],
                        job.manifest_hash,
                        job.binding_hash,
                        state_hash,
                        hashes["raw"],
                        hashes["report"],
                        original,
                        active,
                        "whole_original_candidate",
                        False,
                        False,
                        concrete,
                        "unclassified"
                        if label is None
                        else "needs_independent_validation"
                        if concrete
                        else "excluded_ambiguous",
                    ),
                    strict=True,
                )
            )
        )
    csv_path = stage / "review_feedback.csv"
    with csv_path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
        handle.flush()
        os.fsync(handle.fileno())
    csv_sha = file_hash(csv_path)
    json_path = stage / "review_feedback.json"
    manifest = {
        "schema": FEEDBACK_SCHEMA,
        "mode": "operator_candidate_feedback_review_only",
        "manifest_sha256": job.manifest_hash,
        "binding_sha256": job.binding_hash,
        "state_sha256": state_hash,
        "review_revision": state["revision"],
        "scope": "whole_original_candidate",
        "automatic_training_allowed": False,
        "pixel_truth": False,
        "records": records,
        "csv": {"path": csv_path.name, "sha256": csv_sha},
        "note": "Optional rejection reasons describe a whole reviewed candidate, not labels for its pixels. No automated training, contour removal, or value inference. Mixed, unknown and unclassified are excluded from future training-label candidates. Other classes still need independent validation; dashed_topo_or_hydro is a broad nuisance label, not a verified river subclass. Null/empty CSV means no class selected.",
    }
    with json_path.open("xb") as handle:
        handle.write(_json(manifest))
        handle.flush()
        os.fsync(handle.fileno())
    return {
        "schema": FEEDBACK_SCHEMA,
        "json": {"path": json_path.name, "sha256": file_hash(json_path)},
        "csv": {"path": csv_path.name, "sha256": csv_sha},
        "records": len(records),
        "independent_validation_candidates": sum(
            r["future_independent_validation_candidate"] for r in records
        ),
        "automatic_training_allowed": False,
    }


def _write_export(job, state, stage):
    counts = {k: 0 for k in STATES}
    files = []
    provenance = []
    for sheet_name, sheet in job.sheets.items():
        sub = stage / sheet_name
        sub.mkdir()
        for layer, source in sheet.frames.items():
            rows = {k: [] for k in set(MODES.values())}
            statuses, values, keys = [], [], []
            for index, row in enumerate(source.itertuples(index=False)):
                key = f"{sheet_name}/{layer}/{int(row.Id)}"
                c = job.candidates[key]
                decision = state["decisions"].get(key)
                status = decision["state"] if decision else "pending"
                checked = bool(decision and decision["value_verified"])
                value_status = (
                    "unknown"
                    if c["value"] is None
                    else ("verified_existing" if checked else "unverified_auto_draft")
                )
                rows[MODES[status]].append(index)
                counts[status] += 1
                statuses.append(status)
                values.append(value_status)
                keys.append(key)
                provenance.append(
                    {
                        "key": key,
                        "geometry_sha256": c["geometry_sha256"],
                        "decision": status,
                        "value_review": value_status,
                        "original_value": c["value"],
                        "original_method": c["method"],
                        "decision_record": decision,
                    }
                )
            augmented = source.copy()
            augmented["ReviewState"] = pd.Series(
                statuses, index=source.index, dtype="object"
            )
            augmented["ValueReview"] = pd.Series(
                values, index=source.index, dtype="object"
            )
            augmented["ReviewKey"] = pd.Series(keys, index=source.index, dtype="object")
            augmented = augmented[
                [c for c in augmented.columns if c != augmented.geometry.name]
                + [augmented.geometry.name]
            ]
            for group, indices in sorted(rows.items()):
                frame = augmented.iloc[indices].copy()
                path = sub / f"{layer}_{group}.gpkg"
                frame.to_file(
                    path,
                    driver="GPKG",
                    layer=group,
                    index=False,
                    geometry_type="LineString",
                )
                got = gpd.read_file(path, layer=group)
                require(
                    list(got.columns) == list(frame.columns)
                    and len(got) == len(frame)
                    and got.crs == frame.crs
                    and list(got.geometry.to_wkb()) == list(frame.geometry.to_wkb()),
                    "Export did not retain original geometry/CRS/schema",
                )
                require(
                    all(
                        _cell_equal(a, b)
                        for col in frame.columns
                        if col != frame.geometry.name
                        for a, b in zip(got[col], frame[col])
                    ),
                    "Export did not retain original attributes",
                )
                files.append(
                    {
                        "path": path.relative_to(stage).as_posix(),
                        "sha256": file_hash(path),
                        "features": len(frame),
                        "sheet": sheet_name,
                        "source_layer": layer,
                        "review_only": True,
                    }
                )
    require(
        sum(counts.values()) == len(job.candidates), "Review export lost candidates"
    )
    feedback = _write_feedback(job, state, stage)
    manifest = {
        "schema": EXPORT_FEEDBACK_SCHEMA,
        "mode": "assisted_review_only",
        "automatic": False,
        "scientific_certification": False,
        "binding": job.binding,
        "binding_sha256": job.binding_hash,
        "review_revision": state["revision"],
        "state_sha256": _hash(state),
        "created_utc": _now(),
        "counts": counts,
        "files": files,
        "feedback": feedback,
        "features": provenance,
        "note": "Confirmed is assisted geometry review, not an automatic or scientific certification. No value or coordinate was edited. Deferred is pending. Unknown Z remains NULL; auto draft Z remains unverified unless explicitly confirmed.",
    }
    with (stage / "review_export.json").open("xb") as handle:
        handle.write(_json(manifest))
        handle.flush()
        os.fsync(handle.fileno())
    return counts


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, session):
        from gravdigitizer.review_transect_adapter import ReviewTransectAdapter

        self.session = session
        self.transect = ReviewTransectAdapter(session)
        self.token = secrets.token_urlsafe(32)
        super().__init__(("127.0.0.1", 0), ReviewHandler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.origin = f"http://{self.host}"
        self.url = f"{self.origin}/{self.token}/"


class ReviewHandler(BaseHTTPRequestHandler):
    """Strict loopback-only routes. No arbitrary filesystem or network proxy."""

    server_version = "GravDigitizerReview"
    sys_version = ""

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def log_message(self, fmt, *args):
        pass  # no capability token, source data or candidate details in logs

    def _send(self, status, data, content_type="application/json; charset=utf-8"):
        body = _json(data) if content_type.startswith("application/json") else data
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _route(self, *, post=False):
        origin = self.headers.get("Origin")
        require(
            self.client_address[0] == "127.0.0.1"
            and self.headers.get_all("Host") == [self.server.host]
            and (
                origin is None or self.headers.get_all("Origin") == [self.server.origin]
            )
            and self.headers.get("Sec-Fetch-Site") not in {"cross-site", "same-site"},
            "Forbidden non-local or cross-origin request",
        )
        base = f"/{self.server.token}/"
        require(
            self.path.startswith(base)
            and "?" not in self.path
            and "#" not in self.path,
            "Unknown review route",
        )
        if post:
            require(
                self.headers.get_all("Origin") == [self.server.origin]
                and self.headers.get_all("X-Review-Token") == [self.server.token],
                "Forbidden review mutation",
            )
        return self.path[len(base) :]

    def _body(self):
        lengths = self.headers.get_all("Content-Length")
        require(
            self.headers.get("Transfer-Encoding") is None
            and self.headers.get_all("Content-Type") == ["application/json"]
            and lengths is not None
            and len(lengths) == 1
            and re.fullmatch(r"[0-9]{1,5}", lengths[0]) is not None,
            "Expected bounded JSON request",
        )
        length = int(lengths[0])
        require(0 < length <= 16384, "Review request too large")
        raw = self.rfile.read(length)
        require(len(raw) == length, "Incomplete request")
        value = _strict_json(raw)
        require(isinstance(value, dict), "Expected JSON object")
        return value

    def do_GET(self):
        from gravdigitizer.candidate_review_ui import PAGE

        try:
            route = self._route()
        except (ValueError, KeyError) as exc:
            self._send(403, {"error": str(exc)})
            return
        job = self.server.session.job
        try:
            if route == "":
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif route == "api/job":
                self._send(
                    200,
                    {**job.public_job(), "state": self.server.session.public_state()},
                )
            elif route.startswith("api/sheet/") and route[10:] in job.sheets:
                self._send(200, job.sheet_data(route[10:]))
            elif route.startswith("api/image/") and route[10:] in job.sheets:
                name = route[10:]
                job.recheck_sheet(name)
                png = job.sheets[name].image
                if png is None:
                    self._send(409, {"error": "Blocked sheet has no verified overlay"})
                else:
                    self._send(200, png, "image/png")
            else:
                self._send(404, {"error": "Unknown review API"})
        except (ValueError, OSError, TypeError, KeyError, RuntimeError) as exc:
            self._send(409, {"error": str(exc)})

    def do_POST(self):
        try:
            route = self._route(post=True)
        except (ValueError, KeyError) as exc:
            self._send(403, {"error": str(exc)})
            return
        try:
            body = self._body()
            session = self.server.session
            if route == "api/decision" and set(body) in (
                {"revision", "key", "state", "value_verified"},
                {"revision", "key", "state", "value_verified", "rejection_class"},
            ):
                self._send(200, session.decide(**body))
            elif route == "api/undo" and set(body) == {"revision"}:
                self._send(200, session.undo(**body))
            elif route == "api/export" and set(body) == {"revision"}:
                self._send(200, session.export(**body))
            elif route == "api/transect/context" and set(body) == {
                "sheet",
                "revision",
                "binding",
                "display_grid",
            }:
                self._send(200, self.server.transect.context(**body))
            elif route == "api/transect/preview":
                self._send(200, self.server.transect.preview(body))
            elif route == "api/transect/export":
                self._send(200, self.server.transect.export(body))
            elif route == "api/close" and set(body) == {"revision"}:
                with session.mutex:
                    session._revision(body["revision"])
                    self._send(200, {"status": "closed"})
                    session.close()
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self._send(400, {"error": "Unknown review action or fields"})
        except (ValueError, OSError, TypeError, KeyError, RuntimeError) as exc:
            self._send(409, {"error": str(exc)})


def serve_review(manifest, session, draft_output=None, *, open_browser=True):
    job = ReviewJob(manifest, draft_output)
    store = ReviewSession(job, session)
    try:
        with ReviewServer(store) as server:
            print(f"Review ready: {server.url}", flush=True)
            print(
                "Local review only. Decisions are saved in the selected session folder. Ctrl+C to stop.",
                flush=True,
            )
            if open_browser:
                webbrowser.open(server.url)
            try:
                server.serve_forever(poll_interval=0.25)
            except KeyboardInterrupt:
                pass
    finally:
        store.close()
    return 0
