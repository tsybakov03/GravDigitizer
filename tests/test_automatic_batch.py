"""Small synthetic fully bound completed reports; no private data/model."""

import csv
import json
import subprocess
import sys

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from gravdigitizer import automatic_batch as ab
from gravdigitizer.apply_values import layer_fingerprint
from gravdigitizer.export import ContourFeature, export_contours
from gravdigitizer.restore_gaps import file_hash, raster_sidecar_hashes


def make_sheet(root, sheet, disposition="merge", offset=0):
    location = root / sheet
    location.mkdir()
    crs = None if disposition == "pixel_only" else "EPSG:32631"
    paths = {
        k: location / v
        for k, v in {
            "main": "main.gpkg",
            "review": "review.gpkg",
            "unmasked": "unmasked.gpkg",
            "raw": "raw.tif",
            "report": "report.json",
            "textmask": "mask.png",
            "values": "values.csv",
            "gap": "gap.csv",
        }.items()
    }
    for key, method in (
        ("main", "unassigned"),
        ("review", "semantic_review"),
        ("unmasked", "unmasked_audit"),
    ):
        export_contours(
            paths[key],
            [
                ContourFeature(
                    geometry=[(offset, 10), (offset + 10, 20)],
                    confidence=0.75,
                    source="raw.tif",
                    label_method=method,
                    label_confidence=0.0 if key == "main" else None,
                )
            ],
            crs=crs,
        )
    with rasterio.open(
        paths["raw"],
        "w",
        driver="GTiff",
        width=64,
        height=64,
        count=1,
        dtype="uint8",
        transform=from_origin(0, 64, 1, 1),
        crs=crs,
    ) as dst:
        dst.write(np.full((64, 64), 255, np.uint8), 1)
    Image.fromarray(np.zeros((64, 64), np.uint8)).save(paths["textmask"])
    fp = {k: layer_fingerprint(paths[k]) for k in ab.VECTOR_KEYS}
    m = {
        "status": "completed",
        "labeled_count": 0,
        "input": "raw.tif",
        "output": "main.gpkg",
        "semantic_review_layer": "review.gpkg",
        "unmasked_audit_layer": "unmasked.gpkg",
        "values_review_csv": "values.csv",
        "text_mask": "mask.png",
        "text_mask_removed_pixels": 0,
        "text_regions": [],
        "width": 64,
        "height": 64,
        "crs": crs,
        "transform": list(from_origin(0, 64, 1, 1))[:6],
        "georef_source": "internal",
        "georef_status": "georeferenced" if crs else "none",
        "coordinate_space": "world" if crs else "pixel_centers_x_col_y_row",
        "georef_approximate": False,
        "output_crs": crs,
        "rectified": False,
        "resampled": False,
        "working_pixel_coordinates": True,
        "source_fingerprints": {k: fp[k] for k in ("main", "review")},
        "semantic_classifications": [
            {"layer": "main", "Id": 1, "candidate_index": 0},
            {"layer": "review", "Id": 1, "candidate_index": 1},
        ],
        "gap_ocr_review": {
            "status": "completed",
            "unmasked_fingerprint": fp["unmasked"],
            "proposals": [],
            "csv": "gap.csv",
        },
    }
    paths["report"].write_text(json.dumps({"maps": [m]}))
    with paths["values"].open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "layer",
                "Id",
                "candidate_index",
                "source_fingerprint",
                "approved",
                "approved_value",
                "Z_mGal",
                "Z_method",
            ]
        )
        writer.writerow(["main", 1, 0, fp["main"], "False", "", "", "unassigned"])
        writer.writerow(["review", 1, 1, fp["review"], "False", "", "", "unassigned"])
    paths["gap"].write_text(
        "proposal_index,source_raster,unmasked_fingerprint,status,unmasked_path_index_a,unmasked_path_index_b,endpoint_a_px,endpoint_b_px,readings_json\n"
    )
    item = {
        "sheet": sheet,
        "disposition": disposition,
        "calibration": None,
        "profile_review": False,
        "paths": {k: str(v.relative_to(root)) for k, v in paths.items()},
        "sha256": {k: file_hash(v) for k, v in paths.items()},
        "sidecars": raster_sidecar_hashes(paths["raw"]),
    }
    return item, paths


def manifest(root, items):
    path = root / "manifest.json"
    path.write_text(
        json.dumps({"schema": 1, "merge_crs": "EPSG:32631", "sheets": items})
    )
    return path


def test_separate_unsafe_and_exact_lineage_resume(tmp_path):
    a, ap = make_sheet(tmp_path, "a")
    b, bp = make_sheet(tmp_path, "b", offset=25)
    p, pp = make_sheet(tmp_path, "p", "pixel_only")
    f, fp = make_sheet(tmp_path, "f", "conflicting")
    m = manifest(tmp_path, [a, b, p, f])
    out = tmp_path / "result"
    result = ab.run_batch(m, out)
    assert result["status"] == "completed"
    got = gpd.read_file(out / "mosaic/main.gpkg")
    assert list(got.Id) == [1, 2] and got.Z_mGal.isna().all()
    assert got.geometry.iloc[0].wkb == gpd.read_file(ap["main"]).geometry.iloc[0].wkb
    assert got.geometry.iloc[1].wkb == gpd.read_file(bp["main"]).geometry.iloc[0].wkb
    assert file_hash(out / "p/main.gpkg") == file_hash(pp["main"])
    assert file_hash(out / "f/main.gpkg") == file_hash(fp["main"])
    assert ab.run_batch(m, out, resume=True) == result


def test_stale_input_and_edited_approval_refused(tmp_path):
    a, paths = make_sheet(tmp_path, "a")
    m = manifest(tmp_path, [a])
    paths["values"].write_text(paths["values"].read_text().replace("False", "True"))
    with pytest.raises(ValueError, match="Stale"):
        ab.run_batch(m, tmp_path / "bad")
    a["sha256"]["values"] = file_hash(paths["values"])
    m = manifest(tmp_path, [a])
    with pytest.raises(ValueError, match="manual"):
        ab.run_batch(m, tmp_path / "bad2")
    assert not (tmp_path / "bad2/batch.json").exists()


def test_stale_resume_refused(tmp_path):
    a, _ = make_sheet(tmp_path, "a")
    m = manifest(tmp_path, [a])
    out = tmp_path / "result"
    ab.run_batch(m, out)
    (out / "a/main.gpkg").write_bytes(b"stale")
    with pytest.raises(ValueError, match="checkpoint"):
        ab.run_batch(m, out, resume=True)


def test_pixel_cannot_merge_or_calibrate(tmp_path):
    a, _ = make_sheet(tmp_path, "a", "pixel_only")
    a["disposition"] = "merge"
    with pytest.raises(ValueError, match="Merge requires"):
        ab.run_batch(manifest(tmp_path, [a]), tmp_path / "bad")
    a["disposition"] = "pixel_only"
    a["calibration"] = ab.CALIBRATION
    with pytest.raises(ValueError, match="Unsafe"):
        ab.run_batch(manifest(tmp_path, [a]), tmp_path / "bad2")


def test_path_escape_and_duplicate_sheet(tmp_path):
    a, _ = make_sheet(tmp_path, "a")
    with pytest.raises(ValueError, match="duplicate"):
        ab.run_batch(manifest(tmp_path, [a, a]), tmp_path / "bad")
    a["paths"]["raw"] = "../outside.tif"
    with pytest.raises(ValueError, match="relative"):
        ab.run_batch(manifest(tmp_path, [a]), tmp_path / "bad2")


def test_failed_optional_does_not_publish(tmp_path, monkeypatch):
    a, _ = make_sheet(tmp_path, "a")
    a["calibration"] = ab.CALIBRATION

    def fail(*args):
        raise ValueError("synthetic optical error")

    monkeypatch.setattr(ab, "run_optional", fail)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="optical"):
        ab.run_batch(manifest(tmp_path, [a]), out)
    assert not (out / "a").exists() and not (out / "batch.json").exists()


def test_real_cli_optional_opt_in(tmp_path):
    a, paths = make_sheet(tmp_path, "a")
    a["calibration"] = ab.CALIBRATION
    a["profile_review"] = True
    m = manifest(tmp_path, [a])
    out = tmp_path / "out"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "gravdigitizer.automatic_batch",
            str(m),
            "--output",
            str(out),
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((out / "a/auto_values.json").read_text())["maps"][0]
    assert report["automatic_value_draft"]["experimental"] is True
    assert report["labeled_count"] == 0
    assert report["output"] == str(out / "a/main.gpkg")
    audit = json.loads((out / "a/profile_review.json").read_text())
    assert audit["review_only"] is True
    assert file_hash(paths["main"]) == a["sha256"]["main"]


def test_actual_native_crs_mismatch_refused(tmp_path):
    a, paths = make_sheet(tmp_path, "a")
    with rasterio.open(paths["raw"], "r+") as raw:
        raw.crs = "EPSG:32632"
    a["sha256"]["raw"] = file_hash(paths["raw"])
    a["sidecars"] = raster_sidecar_hashes(paths["raw"])
    with pytest.raises(ValueError, match="native source dimensions/CRS"):
        ab.run_batch(manifest(tmp_path, [a]), tmp_path / "refused")


def test_rehashed_mosaic_tamper_refused(tmp_path):
    a, _ = make_sheet(tmp_path, "a")
    m = manifest(tmp_path, [a])
    out = tmp_path / "result"
    ab.run_batch(m, out)
    target = out / "mosaic/main.gpkg"
    frame = gpd.read_file(target)
    frame["Z_mGal"] = -123.5
    frame["Method"] = "auto_ocr_draft"
    frame.to_file(target, driver="GPKG", layer="contours")
    report = json.loads((out / "batch.json").read_text())
    report["mosaic"] = ab.checksum_tree(out / "mosaic")
    (out / "batch.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="lineage"):
        ab.run_batch(m, out, resume=True)


def test_rehashed_hidden_layer_refused(tmp_path):
    a, _ = make_sheet(tmp_path, "a")
    m = manifest(tmp_path, [a])
    out = tmp_path / "result"
    ab.run_batch(m, out)
    target = out / "mosaic/main.gpkg"
    gpd.read_file(target).to_file(target, driver="GPKG", layer="hidden")
    report = json.loads((out / "batch.json").read_text())
    report["mosaic"] = ab.checksum_tree(out / "mosaic")
    (out / "batch.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="one output"):
        ab.run_batch(m, out, resume=True)


def test_duplicate_csv_header_refused(tmp_path):
    a, paths = make_sheet(tmp_path, "a")
    text = paths["values"].read_text()
    lines = text.splitlines()
    paths["values"].write_text(
        "\n".join([lines[0] + ",approved", *(line + ",False" for line in lines[1:])])
        + "\n"
    )
    a["sha256"]["values"] = file_hash(paths["values"])
    with pytest.raises(ValueError, match="duplicate header"):
        ab.run_batch(manifest(tmp_path, [a]), tmp_path / "refused")


def test_job_root_package_shadow_isolated(tmp_path):
    a, _ = make_sheet(tmp_path, "a")
    a["calibration"] = ab.CALIBRATION
    a["profile_review"] = True
    # Inert sentinel only: any untrusted import would raise and fail the run.
    shadow = tmp_path / "gravdigitizer"
    shadow.mkdir()
    (shadow / "__init__.py").write_text(
        "raise RuntimeError('UNTRUSTED PACKAGE IMPORTED')\n"
    )
    result = ab.run_batch(manifest(tmp_path, [a]), tmp_path / "output")
    assert result["status"] == "completed"
