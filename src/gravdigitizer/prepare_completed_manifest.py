"""Prepare an exact completed-report manifest from an explicit local sheet policy.

This is a read-only source audit and digest preparation step, not extraction,
calibration, georeferencing, source approval or inference.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from pyproj import network

from gravdigitizer.automatic_batch import (
    CALIBRATION,
    digest,
    local_path,
    manifest_sheets,
    read_json,
    require,
    validate_source,
    verify_hashes,
    write_json,
)
from gravdigitizer.restore_gaps import file_hash, raster_sidecar_hashes

POLICY_FIELDS = {
    "sheet",
    "disposition",
    "calibration",
    "profile_review",
    "raw",
    "report",
    "artifact_directory",
    "gcps",
}
OPTIONAL_POLICY_FIELDS = {"expected_raw_sha256"}
WINDOWS_DEVICE_IDS = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def _local_directory(root: Path, value: str) -> Path:
    require(isinstance(value, str) and value, "Explicit artifact directory required")
    p = Path(value)
    require(not p.is_absolute() and ".." not in p.parts, "Artifact directory must be relative")
    p = root / p
    require(p.resolve().is_relative_to(root), "Artifact directory escapes policy root")
    for component in (p, *p.parents):
        if component == root:
            break
        require(not component.is_symlink(), "Symlink artifact directory prohibited")
    require(p.is_dir(), "Artifact directory does not exist")
    return p.resolve()


def _artifact(root: Path, directory: Path, recorded: object) -> Path:
    # The report can contain an absolute/stale path. Never follow it. A caller
    # explicitly chooses the directory and only the recorded basename is used.
    require(isinstance(recorded, str) and recorded, "Missing report artifact name")
    name = Path(recorded).name
    require(name not in {"", ".", ".."}, "Invalid report artifact basename")
    return local_path(root, (directory / name).relative_to(root).as_posix())


def _sidecars(raw: Path) -> dict:
    # Do not dereference an arbitrary symlink with an apparent sidecar name.
    for path in raw.parent.iterdir():
        if (
            path.stem.casefold() == raw.stem.casefold()
            or path.name.casefold().startswith(raw.name.casefold() + ".")
        ) and path.is_symlink():
            raise ValueError("Symlink raster sidecar prohibited")
    return raster_sidecar_hashes(raw)


def _make_item(root: Path, item: dict) -> dict:
    require(
        isinstance(item, dict)
        and POLICY_FIELDS <= set(item) <= POLICY_FIELDS | OPTIONAL_POLICY_FIELDS,
        "Invalid explicit sheet policy fields",
    )
    require(
        isinstance(item["sheet"], str)
        and item["sheet"].casefold() not in WINDOWS_DEVICE_IDS,
        "Windows reserved device sheet ID prohibited",
    )
    require(
        item["disposition"] in {"merge", "pixel_only", "conflicting"}
        and item["calibration"] in {None, CALIBRATION}
        and type(item["profile_review"]) is bool,
        "Explicit disposition, calibration and profile policy are required",
    )
    raw = local_path(root, item["raw"])
    raw_sha = file_hash(raw)
    if "expected_raw_sha256" in item:
        require(raw_sha == digest(item["expected_raw_sha256"]),
                "Original expected raw SHA-256 mismatch")
    report = local_path(root, item["report"])
    directory = _local_directory(root, item["artifact_directory"])
    report_sha = file_hash(report)
    data = read_json(report)
    require(
        isinstance(data, dict)
        and isinstance(data.get("maps"), list)
        and len(data["maps"]) == 1,
        "Exactly one original map report is required; do not split aggregate reports",
    )
    m = data["maps"][0]
    require(isinstance(m, dict), "Invalid map report")
    gap = m.get("gap_ocr_review")
    require(isinstance(gap, dict), "Missing original gap evidence")
    paths = {
        "raw": raw,
        "report": report,
        "main": _artifact(root, directory, m.get("output")),
        "review": _artifact(root, directory, m.get("semantic_review_layer")),
        "unmasked": _artifact(root, directory, m.get("unmasked_audit_layer")),
        "values": _artifact(root, directory, m.get("values_review_csv")),
        "gap": _artifact(root, directory, gap.get("csv")),
        "textmask": _artifact(root, directory, m.get("text_mask")),
    }
    if item["gcps"] is not None:
        paths["gcps"] = local_path(root, item["gcps"])
    # The digest and filename snapshot must not be used to approve edited or
    # stale artifacts. The existing strict validator is called on every sheet.
    hashes = {kind: file_hash(path) for kind, path in paths.items()}
    require(hashes["report"] == report_sha, "Source report changed during preparation")
    require(hashes["raw"] == raw_sha, "Source raw changed during preparation")
    return {
        "sheet": item["sheet"],
        "disposition": item["disposition"],
        "calibration": item["calibration"],
        "profile_review": item["profile_review"],
        "paths": {kind: path.relative_to(root).as_posix() for kind, path in paths.items()},
        "sha256": hashes,
        "sidecars": _sidecars(raw),
    }


def prepare_manifest(policy, output) -> dict:
    """Prepare a fresh, validated manifest; never change input or existing files."""
    require(not network.is_network_enabled(), "Offline PROJ only")
    policy = Path(policy).absolute()
    require(policy.is_file() and policy.resolve() == policy, "Local nonsymlink policy required")
    root = policy.parent.resolve()
    output = Path(output).absolute()
    require(
        output.parent == root
        and output.resolve() == output
        and output.suffix.casefold() == ".json"
        and not output.exists()
        and not output.is_symlink(),
        "Fresh JSON output in the policy directory required",
    )
    policy_hash = file_hash(policy)
    source = read_json(policy)
    require(
        isinstance(source, dict)
        and set(source) == {"schema", "merge_crs", "sheets"}
        and type(source["schema"]) is int
        and source["schema"] == 1
        and isinstance(source["merge_crs"], str)
        and source["merge_crs"]
        and isinstance(source["sheets"], list)
        and source["sheets"],
        "Invalid explicit policy schema",
    )
    manifest = {
        "schema": 1,
        "merge_crs": source["merge_crs"],
        "sheets": [_make_item(root, item) for item in source["sheets"]],
    }
    crs, items = manifest_sheets(root, manifest)
    for item, paths in items:
        require(
            item["sheet"].casefold() not in {"mosaic", "batch", "manifest", "lock"},
            "Reserved sheet ID",
        )
        raw = paths["raw"]
        require(
            not (
                output.parent == raw.parent
                and (
                    output.stem.casefold() == raw.stem.casefold()
                    or output.name.casefold().startswith(raw.name.casefold() + ".")
                )
            ),
            "Output must not create a raster sidecar",
        )
        validate_source(root, item, paths, crs)
    require(file_hash(policy) == policy_hash, "Policy changed during preparation")
    for item, paths in items:
        verify_hashes(item, paths)
    # Stage in the same directory; an exclusive link cannot overwrite an input
    # or existing manifest even if it appears between validation and publish.
    with tempfile.TemporaryDirectory(prefix=".prepare-manifest-", dir=root) as temp:
        stage = Path(temp) / "manifest.json"
        write_json(stage, manifest)
        require(file_hash(policy) == policy_hash, "Policy changed before publication")
        for item, paths in items:
            verify_hashes(item, paths)
        os.link(stage, output)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = prepare_manifest(args.policy, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Manifest not prepared: {exc}\n")
    print(json.dumps({"status": "prepared", "sheets": len(result["sheets"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
