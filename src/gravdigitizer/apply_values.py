"""Apply explicit human-reviewed physical gravity values without retracing."""

from __future__ import annotations

import csv
import hashlib
import math
import re
from pathlib import Path

_SHAPE_EXTS = (".shp", ".shx", ".dbf", ".prj", ".cpg", ".sbn", ".sbx", ".qix", ".qpj")


def layer_fingerprint(path: str | Path) -> str:
    """Byte-level binding of a vector and essential projection/attribute sidecars."""
    path = Path(path)
    if path.suffix.casefold() not in {".shp", ".gpkg"} or not path.is_file():
        raise ValueError(f"Expected an existing Shapefile or GeoPackage: {path}")
    if path.suffix.casefold() == ".gpkg":
        if any(
            Path(str(path) + suffix).exists() for suffix in ("-wal", "-journal", "-shm")
        ):
            raise ValueError(
                "GeoPackage has active journal sidecars; close GIS editors before review"
            )
        files = [(".gpkg", path)]
    else:
        files = []
        for ext in _SHAPE_EXTS[:5]:
            matches = [
                p
                for p in path.parent.iterdir()
                if p.name.casefold() == path.with_suffix(ext).name.casefold()
            ]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous Shapefile sidecar: {ext}")
            if not matches:
                if ext in {".shp", ".shx", ".dbf"}:
                    raise ValueError(f"Missing Shapefile sidecar: {ext}")
                continue
            files.append((ext, matches[0]))
    digest = hashlib.sha256()
    for suffix, item in files:
        digest.update(suffix.encode("ascii") + b"\0")
        digest.update(str(item.stat().st_size).encode("ascii") + b"\0")
        with item.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return "sha256:" + digest.hexdigest()


def _signed_value(raw):
    value = str(raw or "").strip()
    # Require explicit physical sign, except numeric zero. Avoid locale guessing,
    # exponents, NaN and infinities in approved values.
    if not re.fullmatch(r"[+-](?:\d+(?:\.\d*)?|\.\d+)|0(?:\.0+)?", value):
        raise ValueError(
            "approved_value must be explicitly signed decimal mGal (e.g. -38.5 or +12.0; zero may be 0)"
        )
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("approved_value must be finite")
    return number


def apply_review_values(input, review, output, *, replace_existing=False) -> dict:
    """Write new layer with only explicit, source-bound reviewed Id values."""
    import geopandas as gpd
    import pandas as pd

    source, csv_path, destination = map(Path, (input, review, output))
    if destination.suffix.casefold() not in {".shp", ".gpkg"}:
        raise ValueError("Output must end in .shp or .gpkg")
    if source.resolve() == destination.resolve() or (
        source.parent.resolve() == destination.parent.resolve()
        and source.stem.casefold() == destination.stem.casefold()
    ):
        raise ValueError("Output must use a separate basename from the input")
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    # Refuse even a partial set of existing Shapefile sidecars.
    output_names = {destination.name.casefold()}
    if destination.suffix.casefold() == ".shp":
        if source.suffix.casefold() != ".shp":
            raise ValueError(
                "GeoPackage to Shapefile may truncate attributes; use GeoPackage for approved output"
            )
        from gravdigitizer.georef import discover_rasters

        if destination.parent.is_dir() and any(
            p.stem.casefold() == destination.stem.casefold()
            for p in discover_rasters(destination.parent)
        ):
            raise ValueError(
                "Shapefile basename collides with raster and could change CRS sidecars"
            )
        output_names.update(
            destination.with_suffix(ext).name.casefold() for ext in _SHAPE_EXTS
        )
    else:
        output_names.update(
            (destination.name + suffix).casefold()
            for suffix in ("-wal", "-shm", "-journal")
        )
    if destination.parent.is_dir() and any(
        p.name.casefold() in output_names for p in destination.parent.iterdir()
    ):
        raise FileExistsError("Review output or sidecar exists; choose a fresh name")
    fingerprint = layer_fingerprint(source)
    if source.suffix.casefold() == ".gpkg" and len(gpd.list_layers(source)) != 1:
        raise ValueError(
            "Apply-values requires a single-layer GeoPackage for unambiguous IDs"
        )
    frame = gpd.read_file(source)
    required_fields = {"Id", "Z_mGal", "Method", "LConf"}
    if not required_fields <= set(frame.columns):
        raise ValueError("Input missing GravDigitizer value/provenance fields")
    if frame.Id.isna().any() or not frame.Id.is_unique:
        raise ValueError("Input Id must be unique and non-null")
    index_by_id = {}
    for i, identifier in enumerate(frame.Id):
        if isinstance(identifier, bool) or not re.fullmatch(
            r"[1-9]\d*", str(identifier)
        ):
            raise ValueError("Input Id must contain positive integer IDs")
        index_by_id[int(identifier)] = i
    approved = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"layer", "Id", "source_fingerprint", "approved", "approved_value"}
        if (
            reader.fieldnames is None
            or not required <= set(reader.fieldnames)
            or len(set(reader.fieldnames)) != len(reader.fieldnames)
        ):
            raise ValueError(
                "Review CSV missing required unique approval/fingerprint columns"
            )
        for n, row in enumerate(reader, 2):
            flag = str(row.get("approved") or "").strip().casefold()
            if flag in {"", "false", "0", "no"}:
                continue
            if flag not in {"true", "1", "yes"}:
                raise ValueError(f"Invalid approved flag at CSV row {n}")
            if row.get("layer") != "main":
                raise ValueError(
                    f"Only explicit main-layer approvals are accepted (CSV row {n})"
                )
            if row.get("source_fingerprint") != fingerprint:
                raise ValueError(
                    f"Approved CSV row {n} does not match exact source vector fingerprint"
                )
            raw_id = str(row.get("Id") or "").strip()
            if not re.fullmatch(r"[1-9]\d*", raw_id) or int(raw_id) not in index_by_id:
                raise ValueError(f"Unknown or invalid approved Id at CSV row {n}")
            identifier = int(raw_id)
            if identifier in approved:
                raise ValueError(f"Duplicate approved Id {identifier}")
            approved[identifier] = _signed_value(row.get("approved_value"))
    if not approved:
        raise ValueError("Review CSV has no explicitly approved main-layer values")
    changes = []
    for identifier, value in approved.items():
        i = index_by_id[identifier]
        old = frame.Z_mGal.iloc[i]
        previous = None if pd.isna(old) else float(old)
        if previous is not None and previous != value and not replace_existing:
            raise ValueError(
                f"Id {identifier} already has Z_mGal={previous:g}; use --replace-existing only after explicit review"
            )
        if previous == value and not replace_existing:
            continue
        changes.append(
            {
                "Id": identifier,
                "old_value": previous,
                "new_value": value,
                "old_method": None
                if pd.isna(frame.Method.iloc[i])
                else str(frame.Method.iloc[i]),
            }
        )
    # No partial writes: validate every row before applying any changes.
    if not changes:
        raise ValueError(
            "All approved values already match existing values; no new vector needed"
        )
    if layer_fingerprint(source) != fingerprint:
        raise ValueError("Source layer changed during review; regenerate approvals")
    frame["Z_mGal"] = frame["Z_mGal"].astype(float)
    frame["LConf"] = frame["LConf"].astype(float)
    for change in changes:
        i = index_by_id[change["Id"]]
        frame.at[frame.index[i], "Z_mGal"] = change["new_value"]
        frame.at[frame.index[i], "Method"] = "manual_review"
        frame.at[frame.index[i], "LConf"] = 1.0
    if destination.suffix.casefold() == ".shp":
        columns = [c for c in frame.columns if c != frame.geometry.name]
        if any(len(c.encode("utf-8")) > 10 for c in columns) or len(
            {c.casefold() for c in columns}
        ) != len(columns):
            raise ValueError(
                "Shapefile cannot preserve input column names; use GeoPackage"
            )
        for col in columns:
            if any(
                isinstance(v, str) and len(v.encode("utf-8")) > 254 for v in frame[col]
            ):
                raise ValueError(
                    f"Shapefile cannot preserve long UTF-8 field {col}; use GeoPackage"
                )
    destination.parent.mkdir(parents=True, exist_ok=True)
    kwargs = (
        {"driver": "GPKG", "layer": "contours"}
        if destination.suffix.casefold() == ".gpkg"
        else {"driver": "ESRI Shapefile", "encoding": "UTF-8"}
    )
    frame.to_file(destination, index=False, **kwargs)
    return {
        "input": str(source),
        "output": str(destination),
        "review_csv": str(csv_path),
        "source_fingerprint": fingerprint,
        "output_fingerprint": layer_fingerprint(destination),
        "approved_count": len(approved),
        "changed_count": len(changes),
        "feature_count": len(frame),
        "replace_existing": bool(replace_existing),
        "changes": changes,
        "note": "Explicit human approval on existing feature IDs; geometry not retraced or reprojected. Manual confidence reflects approval, not calibrated accuracy.",
    }
