"""Synthetic source-bound manifest preparation, no maps or OCR models."""

import json
import subprocess
import sys

import geopandas as gpd
import pytest
from test_automatic_batch import make_sheet

from gravdigitizer import automatic_batch as ab
from gravdigitizer.prepare_completed_manifest import prepare_manifest
from gravdigitizer.restore_gaps import file_hash


def policy_row(root, sheet, paths, disposition="merge"):
    return {
        "sheet": sheet,
        "disposition": disposition,
        "calibration": None,
        "profile_review": False,
        "raw": paths["raw"].relative_to(root).as_posix(),
        "report": paths["report"].relative_to(root).as_posix(),
        "artifact_directory": paths["main"].parent.relative_to(root).as_posix(),
        "gcps": None,
    }


def write_policy(root, rows):
    p = root / "policy.json"
    p.write_text(json.dumps({"schema": 1, "merge_crs": "EPSG:32631", "sheets": rows}), encoding="utf-8")
    return p


def test_prepare_native_pixel_unicode_and_exact_resume(tmp_path):
    root = tmp_path / "Работа с картами"
    root.mkdir()
    _, a = make_sheet(root, "Лист A")
    _, b = make_sheet(root, "Лист B", "pixel_only")
    marker = a["raw"].with_suffix(".extra")
    marker.write_text("source sidecar", encoding="utf-8")
    policy = write_policy(root, [policy_row(root, "A", a), policy_row(root, "B", b, "pixel_only")])
    before = {p: file_hash(p) for p in (policy, marker, *a.values(), *b.values())}
    first = root / "completed.json"
    call = subprocess.run([sys.executable, "-m", "gravdigitizer.prepare_completed_manifest", str(policy), "--output", str(first)], capture_output=True, text=True, check=False)
    assert call.returncode == 0, call.stdout + call.stderr
    m = json.loads(first.read_text(encoding="utf-8"))
    assert m["sheets"][0]["sidecars"] == {marker.name: file_hash(marker)}
    assert m["sheets"][0]["paths"]["main"] == "Лист A/main.gpkg"
    assert m["sheets"][0]["calibration"] is None
    second = root / "completed2.json"
    prepare_manifest(policy, second)
    assert first.read_bytes() == second.read_bytes()
    out = root / "draft"
    result = ab.run_batch(first, out)
    assert result["status"] == "completed"
    assert len(gpd.read_file(out / "mosaic/main.gpkg")) == 1
    assert file_hash(out / "B/main.gpkg") == file_hash(b["main"])
    assert ab.run_batch(first, out, resume=True) == result
    assert all(file_hash(p) == h for p, h in before.items())
    with pytest.raises(ValueError, match="Fresh JSON"):
        prepare_manifest(policy, first)


def test_edited_approval_refused_without_manifest(tmp_path):
    _, paths = make_sheet(tmp_path, "a")
    p = write_policy(tmp_path, [policy_row(tmp_path, "a", paths)])
    paths["values"].write_text(paths["values"].read_text().replace("False", "True"))
    output = tmp_path / "bad.json"
    with pytest.raises(ValueError, match="manual"):
        prepare_manifest(p, output)
    assert not output.exists()


def test_multi_map_report_refused(tmp_path):
    _, paths = make_sheet(tmp_path, "a")
    p = write_policy(tmp_path, [policy_row(tmp_path, "a", paths)])
    report = json.loads(paths["report"].read_text())
    report["maps"] *= 2
    paths["report"].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Exactly one"):
        prepare_manifest(p, tmp_path / "bad.json")


def test_report_paths_use_basenames_only(tmp_path):
    _, paths = make_sheet(tmp_path, "a")
    p = write_policy(tmp_path, [policy_row(tmp_path, "a", paths)])
    report = json.loads(paths["report"].read_text())
    report["maps"][0]["output"] = "/nonexistent/outside/main.gpkg"
    paths["report"].write_text(json.dumps(report))
    m = prepare_manifest(p, tmp_path / "manifest.json")
    assert m["sheets"][0]["paths"]["main"] == "a/main.gpkg"
    # No artifact-dir guessing or fallback to the report's foreign directory.
    row = policy_row(tmp_path, "a", paths)
    row["artifact_directory"] = ".."
    p = write_policy(tmp_path, [row])
    with pytest.raises(ValueError, match="relative"):
        prepare_manifest(p, tmp_path / "bad.json")


def test_explicit_policy_and_stale_sources(tmp_path):
    _, paths = make_sheet(tmp_path, "a", "pixel_only")
    row = policy_row(tmp_path, "a", paths, "pixel_only")
    row["calibration"] = ab.CALIBRATION
    p = write_policy(tmp_path, [row])
    with pytest.raises(ValueError, match="Unsafe"):
        prepare_manifest(p, tmp_path / "bad.json")
    row["calibration"] = None
    p = write_policy(tmp_path, [row])
    prepared = tmp_path / "manifest.json"
    prepare_manifest(p, prepared)
    paths["raw"].write_bytes(b"not a raster")
    with pytest.raises(ValueError, match="Stale"):
        ab.run_batch(prepared, tmp_path / "draft")


def test_artifact_directory_symlink_refused(tmp_path):
    _, paths = make_sheet(tmp_path, "a")
    link = tmp_path / "link"
    try:
        link.symlink_to(paths["main"].parent, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation unavailable on this host")
    row = policy_row(tmp_path, "a", paths)
    row["artifact_directory"] = "link"
    p = write_policy(tmp_path, [row])
    with pytest.raises(ValueError, match="Symlink"):
        prepare_manifest(p, tmp_path / "bad.json")


def test_expected_raw_hash_rejects_replaced_same_geometry_raster(tmp_path):
    import numpy as np
    import rasterio

    _, paths = make_sheet(tmp_path, "a")
    row = policy_row(tmp_path, "a", paths)
    row["expected_raw_sha256"] = file_hash(paths["raw"])
    policy = write_policy(tmp_path, [row])
    prepared = tmp_path / "good.json"
    prepare_manifest(policy, prepared)
    # Alter pixel bytes without changing filename, CRS, affine or dimensions.
    with rasterio.open(paths["raw"], "r+") as dst:
        dst.write(np.zeros((64, 64), np.uint8), 1)
    with pytest.raises(ValueError, match="expected raw SHA-256 mismatch"):
        prepare_manifest(policy, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()
    row["expected_raw_sha256"] = "not-a-hash"
    policy = write_policy(tmp_path, [row])
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_manifest(policy, tmp_path / "bad.json")


@pytest.mark.parametrize("sheet", ["CON", "prn", "AuX", "NUL", "com1", "COM9", "LPT1", "lpt9"])
def test_windows_device_ids_refused(tmp_path, sheet):
    _, paths = make_sheet(tmp_path, "a")
    policy = write_policy(tmp_path, [policy_row(tmp_path, sheet, paths)])
    with pytest.raises(ValueError, match="Windows reserved device"):
        prepare_manifest(policy, tmp_path / "bad.json")


def test_explicit_calibration_and_profile_preserved(tmp_path):
    _, paths = make_sheet(tmp_path, "a")
    row = policy_row(tmp_path, "a", paths)
    row["calibration"] = ab.CALIBRATION
    row["profile_review"] = True
    p = write_policy(tmp_path, [row])
    m = prepare_manifest(p, tmp_path / "manifest.json")
    assert m["sheets"][0]["calibration"] == ab.CALIBRATION
    assert m["sheets"][0]["profile_review"] is True
    assert gpd.read_file(paths["main"]).Z_mGal.isna().all()


@pytest.mark.parametrize("key", ["raw", "report"])
def test_raw_report_symlink_refused(tmp_path, key):
    _, paths = make_sheet(tmp_path, "a")
    link = tmp_path / ("link" + paths[key].suffix)
    try:
        link.symlink_to(paths[key])
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation unavailable on this host")
    row = policy_row(tmp_path, "a", paths)
    row[key] = link.name
    p = write_policy(tmp_path, [row])
    with pytest.raises(ValueError, match="Symlink"):
        prepare_manifest(p, tmp_path / "bad.json")


def test_exact_file_backed_gcps_and_missing_controls(tmp_path):
    from gravdigitizer.georef import load_raster
    from gravdigitizer.pipeline import load_gcps_with_hash

    _, paths = make_sheet(tmp_path, "a")
    gcps = tmp_path / "controls.csv"
    gcps.write_text("col,row,x,y\n0,0,0.5,63.5\n50,0,50.5,63.5\n0,50,0.5,13.5\n50,50,50.5,13.5\n")
    controls, digest = load_gcps_with_hash(gcps)
    raster = load_raster(paths["raw"], gcps=controls, crs="EPSG:32631")
    report = json.loads(paths["report"].read_text())
    m = report["maps"][0]
    m.update(georef_source="explicit_gcps", gcp_input_count=4,
             gcp_input_source="controls.csv", gcp_input_sha256=digest,
             gcp_rmse_native_units=raster.geo.gcp_rmse,
             transform=list(raster.geo.transform)[:6])
    paths["report"].write_text(json.dumps(report))
    row = policy_row(tmp_path, "a", paths)
    p = write_policy(tmp_path, [row])
    with pytest.raises(ValueError, match="GCP"):
        prepare_manifest(p, tmp_path / "missing.json")
    row["gcps"] = gcps.name
    p = write_policy(tmp_path, [row])
    out = prepare_manifest(p, tmp_path / "manifest.json")
    assert out["sheets"][0]["paths"]["gcps"] == gcps.name
    assert out["sheets"][0]["sha256"]["gcps"] == digest
