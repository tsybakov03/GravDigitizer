"""Synthetic only: source-bound assisted review through engine and actual local CLI."""

import csv
import json
import subprocess
import sys
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer
from shapely.geometry import LineString
from test_automatic_batch import make_sheet, manifest

from gravdigitizer import automatic_batch as ab
from gravdigitizer import candidate_review as cr
from gravdigitizer.apply_values import layer_fingerprint
from gravdigitizer.restore_gaps import file_hash


def _hashes(paths):
    return {str(p): file_hash(p) for p in paths}


def _read_export(session, result):
    return json.loads(
        (session / result["directory"] / "review_export.json").read_text()
    )


def test_exact_native_and_rotated_overlay(tmp_path):
    a, paths = make_sheet(tmp_path, "rotated")
    px = [(14.0, 18.0), (24.25, 28.5), (40.0, 41.0)]
    affine = Affine(2.8, 0.65, 170000, 0.40, -2.9, 1005000)
    t = Transformer.from_crs("EPSG:32632", "EPSG:32631", always_xy=True)
    world = [t.transform(*(affine * (x + 0.5, y + 0.5))) for x, y in px]
    with rasterio.open(
        paths["raw"],
        "w",
        driver="GTiff",
        width=64,
        height=64,
        count=1,
        dtype="uint8",
        transform=affine,
        crs="EPSG:32632",
    ) as dst:
        dst.write(np.full((64, 64), 255, np.uint8), 1)
    for layer in ("main", "review", "unmasked"):
        frame = gpd.read_file(paths[layer])
        frame.geometry = [LineString(world)]
        frame.to_file(paths[layer], driver="GPKG", layer="contours", index=False)
    fp = {k: layer_fingerprint(paths[k]) for k in ab.VECTOR_KEYS}
    report = json.loads(paths["report"].read_text())
    m = report["maps"][0]
    m.update(
        crs="EPSG:32632",
        transform=list(affine)[:6],
        source_fingerprints={k: fp[k] for k in ("main", "review")},
    )
    m["gap_ocr_review"]["unmasked_fingerprint"] = fp["unmasked"]
    paths["report"].write_text(json.dumps(report))
    with paths["values"].open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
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
        for i, k in enumerate(("main", "review")):
            w.writerow([k, 1, i, fp[k], "False", "", "", "unassigned"])
    a["sha256"] = {k: file_hash(v) for k, v in paths.items()}
    p, pp = make_sheet(tmp_path, "pixel", "pixel_only")
    job = cr.ReviewJob(manifest(tmp_path, [a, p]))
    assert np.allclose(
        job.candidates["rotated/main/1"]["points"], px, rtol=0, atol=1e-7
    )
    assert job.candidates["pixel/main/1"]["points"] == [[0.0, 10.0], [10.0, 20.0]]
    assert (
        job.candidates["rotated/main/1"]["geometry_sha256"]
        != job.candidates["pixel/main/1"]["geometry_sha256"]
    )
    assert job.sheets["pixel"].frames["main"].crs is None
    assert job.sheets["rotated"].image.startswith(b"\x89PNG")
    assert _hashes([*paths.values(), *pp.values()]) == {
        str(v): a["sha256"][k] for k, v in paths.items()
    } | {str(v): p["sha256"][k] for k, v in pp.items()}


def test_decisions_resume_undo_and_lossless_separate_export(tmp_path):
    a, ap = make_sheet(tmp_path, "a")
    b, bp = make_sheet(tmp_path, "b", "pixel_only")
    f, fp = make_sheet(tmp_path, "f", "conflicting")
    m = manifest(tmp_path, [a, b, f])
    originals = _hashes([m, *ap.values(), *bp.values(), *fp.values()])
    job = cr.ReviewJob(m)
    folder = tmp_path / "review-session"
    s = cr.ReviewSession(job, folder)
    try:
        assert len(job.candidates) == 6 and s.public_state()["decisions"] == {}
        assert job.sheets["f"].blocked and job.sheets["f"].image is None
        with pytest.raises(ValueError, match="locked"):
            cr.ReviewSession(job, folder)
        with pytest.raises(ValueError, match="Blocked"):
            s.decide(
                revision=0, key="f/main/1", state="confirmed", value_verified=False
            )
        with pytest.raises(ValueError, match="non-null"):
            s.decide(revision=0, key="a/main/1", state="confirmed", value_verified=True)
        s.decide(revision=0, key="a/main/1", state="confirmed", value_verified=False)
        with pytest.raises(ValueError, match="Stale"):
            s.decide(
                revision=0, key="a/review/1", state="rejected", value_verified=False
            )
        s.decide(revision=1, key="a/review/1", state="rejected", value_verified=False)
        s.decide(revision=2, key="b/main/1", state="deferred", value_verified=False)
        assert s.undo(revision=3)["changed_key"] == "b/main/1"
        s.decide(revision=4, key="b/main/1", state="deferred", value_verified=False)
        out = s.export(revision=5)
        report = _read_export(folder, out)
        assert (
            report["automatic"] is False and report["scientific_certification"] is False
        )
        assert report["counts"] == {
            "confirmed": 1,
            "rejected": 1,
            "deferred": 1,
            "pending": 3,
        }
        assert len(report["features"]) == 6 and len(report["files"]) == 18
        root = folder / out["directory"]
        for artifact in report["files"]:
            path = root / artifact["path"]
            frame = gpd.read_file(path)
            original = job.sheets[artifact["sheet"]].frames[artifact["source_layer"]]
            assert file_hash(path) == artifact["sha256"] and frame.crs == original.crs
            for row in frame.itertuples():
                before = original.loc[original.Id == row.Id].iloc[0]
                assert (
                    row.geometry.wkb == before.geometry.wkb
                    and row.Method == before.Method
                    and row.Source == before.Source
                )
                assert np.isnan(row.Z_mGal) and row.ValueReview == "unknown"
        next_out = s.export(revision=5)
        assert next_out["directory"] != out["directory"]
    finally:
        s.close()
    resumed = cr.ReviewSession(cr.ReviewJob(m), folder)
    try:
        assert (
            resumed.public_state()["revision"] == 5
            and resumed.public_state()["decisions"]["a/review/1"]["state"] == "rejected"
        )
        assert resumed.undo(revision=5)["changed_key"] == "b/main/1"
    finally:
        resumed.close()
    assert _hashes([m, *ap.values(), *bp.values(), *fp.values()]) == originals


def _historical_draft(tmp_path):
    item, paths = make_sheet(tmp_path, "a")
    item["calibration"] = ab.CALIBRATION
    m = manifest(tmp_path, [item])
    output = tmp_path / "draft"
    output.mkdir()
    sub = output / "a"
    sub.mkdir()
    fp = {k: layer_fingerprint(paths[k]) for k in ab.VECTOR_KEYS}
    frame = gpd.read_file(paths["main"])
    frame.loc[0, "Z_mGal"] = 0.0
    frame.loc[0, "LConf"] = 0.96
    frame.loc[0, "Method"] = "auto_ocr_draft"
    frame.to_file(sub / "main.gpkg", driver="GPKG", layer="contours", index=False)
    report = {
        "maps": [
            {
                "labeled_count": 1,
                "automatic_value_draft": {
                    "experimental": True,
                    "scientific_certification": False,
                    "method": "auto_ocr_draft",
                    "calibration": cr.HISTORICAL_CALIBRATION,
                    "output_fingerprint": layer_fingerprint(sub / "main.gpkg"),
                    "source_bindings": {
                        **{
                            k: fp[k]
                            if k in ab.VECTOR_KEYS
                            else "sha256:" + item["sha256"][k]
                            for k in paths
                        },
                        "raster_sidecars": item["sidecars"],
                    },
                    "feature_records": [
                        {
                            "Id": 1,
                            "value": 0.0,
                            "confidence": 0.96,
                            "tier": "independent_optical",
                        }
                    ],
                    "tier_counts": {"independent_optical": 1},
                },
            }
        ]
    }
    (sub / "auto_values.json").write_text(json.dumps(report))
    old = {
        "code": {"cli.py": "historical-not-current"},
        "dependencies": {},
        "python": "historical",
    }
    binding = {"manifest_sha256": file_hash(m), "policy": old}
    done = {
        "binding": {"input": item, "policy": old, "source_fingerprints": fp},
        "outputs": ab.checksum_tree(sub),
        "features": 1,
        "labeled": 1,
        "disposition": "merge",
        "source_paths": {"raw": "/historical/not-used"},
    }
    (sub / "done.json").write_text(json.dumps(done))
    (output / "manifest.json").write_text(json.dumps(binding))
    batch = {
        "status": "completed",
        "experimental": True,
        "scientific_certification": False,
        "binding": binding,
        "sheets": [
            {
                "sheet": "a",
                "checkpoint_sha256": file_hash(sub / "done.json"),
                "features": 1,
                "labeled": 1,
                "disposition": "merge",
            }
        ],
        "mosaic": None,
    }
    (output / "batch.json").write_text(json.dumps(batch))
    return m, output, paths


def test_historical_policy_zero_is_not_null_and_tamper(tmp_path):
    m, out, paths = _historical_draft(tmp_path)
    job = cr.ReviewJob(m, out)
    assert (
        job.candidates["a/main/1"]["value"] == 0.0
        and job.candidates["a/review/1"]["value"] is None
    )
    session = cr.ReviewSession(job, tmp_path / "s")
    try:
        session.decide(
            revision=0, key="a/main/1", state="confirmed", value_verified=False
        )
        result = session.export(revision=1)
        f = gpd.read_file(
            session.path / result["directory"] / "a/main_confirmed_assisted.gpkg"
        )
        assert (
            f.Z_mGal.iloc[0] == 0.0 and f.ValueReview.iloc[0] == "unverified_auto_draft"
        )
        session.decide(
            revision=1, key="a/main/1", state="confirmed", value_verified=True
        )
        result = session.export(revision=2)
        f = gpd.read_file(
            session.path / result["directory"] / "a/main_confirmed_assisted.gpkg"
        )
        assert f.Z_mGal.iloc[0] == 0.0 and f.ValueReview.iloc[0] == "verified_existing"
    finally:
        session.close()
    report = out / "a/auto_values.json"
    data = json.loads(report.read_text())
    data["maps"][0]["automatic_value_draft"]["feature_records"][0]["value"] = -1.0
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checkpoint"):
        cr.ReviewJob(m, out)
    # Even if the changed bytes are rehashed into historical checkpoints, report evidence cannot contradict the original draft value.
    done = out / "a/done.json"
    d = json.loads(done.read_text())
    d["outputs"]["auto_values.json"] = file_hash(report)
    done.write_text(json.dumps(d))
    batch = out / "batch.json"
    b = json.loads(batch.read_text())
    b["sheets"][0]["checkpoint_sha256"] = file_hash(done)
    batch.write_text(json.dumps(b))
    with pytest.raises(ValueError, match="value mismatch"):
        cr.ReviewJob(m, out)
    # The original all-null layer was never changed by review or by draft verification.
    assert gpd.read_file(paths["main"]).Z_mGal.isna().all()


def test_failed_atomic_save_and_stale_sources(tmp_path, monkeypatch):
    a, paths = make_sheet(tmp_path, "a")
    m = manifest(tmp_path, [a])
    job = cr.ReviewJob(m)
    folder = tmp_path / "s"
    s = cr.ReviewSession(job, folder)
    before = file_hash(s.state_path)
    original = cr.os.replace
    try:

        def fail(*args):
            raise OSError("synthetic disk error")

        monkeypatch.setattr(cr.os, "replace", fail)
        with pytest.raises(OSError, match="disk error"):
            s.decide(
                revision=0, key="a/main/1", state="confirmed", value_verified=False
            )
        assert file_hash(s.state_path) == before and s.public_state()["revision"] == 0
        monkeypatch.setattr(cr.os, "replace", original)
        raw = paths["raw"]
        raw.write_bytes(raw.read_bytes() + b"x")
        with pytest.raises(ValueError, match="Stale"):
            s.decide(
                revision=0, key="a/main/1", state="confirmed", value_verified=False
            )
        assert file_hash(s.state_path) == before
    finally:
        s.close()
    with pytest.raises(ValueError, match="Stale"):
        cr.ReviewJob(m)


def test_actual_cli_loopback_auth_and_resume(tmp_path):
    a, paths = make_sheet(tmp_path, "a")
    m = manifest(tmp_path, [a])
    folder = tmp_path / "session"
    before = _hashes([m, *paths.values()])
    command = [
        sys.executable,
        "-m",
        "gravdigitizer",
        "review-candidates",
        str(m),
        "--session",
        str(folder),
        "--no-browser",
    ]
    proc = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        line = proc.stdout.readline().strip()
        assert line.startswith("Review ready: "), line
        url = line.split("Review ready: ", 1)[1]
        parsed = urlsplit(url)
        assert parsed.hostname == "127.0.0.1"
        origin = f"http://{parsed.netloc}"
        token = parsed.path.split("/")[1]

        def request(route, data=None, headers=None):
            h = {
                "Origin": origin,
                "X-Review-Token": token,
                "Content-Type": "application/json",
            }
            h.update(headers or {})
            req = urllib.request.Request(
                url + route,
                data=None if data is None else json.dumps(data).encode(),
                headers=h,
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.read()

        html = request("").decode()
        assert (
            "GravDigitizer · Проверка изолиний" in html
            and "fetch(apiBase" in html
            and "innerHTML" not in html
        )
        job = json.loads(request("api/job"))
        assert job["state"]["revision"] == 0
        assert request("api/image/a").startswith(b"\x89PNG")
        action = {
            "revision": 0,
            "key": "a/main/1",
            "state": "confirmed",
            "value_verified": False,
        }
        for bad in (
            {"Origin": "https://example.invalid"},
            {"X-Review-Token": "wrong"},
            {"Host": "example.invalid"},
        ):
            with pytest.raises(urllib.error.HTTPError) as err:
                request("api/decision", action, bad)
            assert err.value.code == 403
        with pytest.raises(urllib.error.HTTPError):
            request("api/sheet/../../manifest.json")
        assert json.loads(request("api/decision", action))["revision"] == 1
        assert json.loads(request("api/close", {"revision": 1}))["status"] == "closed"
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
    resumed = cr.ReviewSession(cr.ReviewJob(m), folder)
    try:
        assert resumed.public_state()["decisions"]["a/main/1"]["state"] == "confirmed"
    finally:
        resumed.close()
    assert _hashes([m, *paths.values()]) == before


def _legacy_resampled_pixel_sheet(tmp_path, name="legacy"):
    """Historical extraction already exported in reduced working pixel centres."""
    from gravdigitizer.georef import load_raster

    item, paths = make_sheet(tmp_path, name, "pixel_only")
    # Distinct native pattern tests the actual recorded nearest/native reader,
    # not just dimensions or a white image that would hide a scale error.
    raw = np.full((64, 64), 255, np.uint8)
    raw[8:50:3, 5:55] = 0
    raw[11:58, 12:14] = 0
    with rasterio.open(
        paths["raw"], "w", driver="GTiff", width=64, height=64, count=1, dtype="uint8"
    ) as dst:
        dst.write(raw, 1)
    original_working = load_raster(paths["raw"], max_dimension=32)
    assert original_working.resampled and not original_working.rectified
    assert original_working.width == original_working.height == 32
    doc = json.loads(paths["report"].read_text())
    report = doc["maps"][0]
    report.update(
        width=32,
        height=32,
        requested_max_dimension=32,
        resampled=True,
        rectified=False,
        working_pixel_coordinates=True,
        georef_approximate=False,
        crs=None,
        output_crs=None,
        transform=None,
        georef_source="none",
        georef_status="none",
        warnings=list(original_working.geo.warnings),
    )
    assert "Raster resampled from 64×64 to 32×32; affine adjusted" in report["warnings"]
    paths["report"].write_text(json.dumps(doc))
    item["sha256"] = {k: file_hash(v) for k, v in paths.items()}
    return item, paths, original_working.image


def test_exact_legacy_working_pixels_reproduced_without_scaling_candidates(tmp_path):
    import io

    from PIL import Image

    legacy, paths, expected_image = _legacy_resampled_pixel_sheet(tmp_path)
    native, native_paths = make_sheet(tmp_path, "native", "pixel_only")
    mp = manifest(tmp_path, [legacy, native])
    before = _hashes([mp, *paths.values(), *native_paths.values()])
    job = cr.ReviewJob(mp)
    sheet = job.sheet_data("legacy")
    assert sheet["blocked"] is None and sheet["display_grid"] == "working_pixels"
    assert sheet["working_grid"] == {
        "grid": "working_pixel_centers",
        "original_width": 64,
        "original_height": 64,
        "width": 32,
        "height": 32,
        "requested_max_dimension": 32,
        "geographic_crs": None,
    }
    assert np.array_equal(
        np.asarray(Image.open(io.BytesIO(job.sheets["legacy"].image))), expected_image
    )
    assert sheet["candidates"][0]["points"] == [
        [0.0, 10.0],
        [10.0, 20.0],
    ]  # no native ×2 scaling
    assert job.sheets["legacy"].frames["main"].crs is None
    assert (
        job.sheets["legacy"].binding["native"]["working_grid"] == sheet["working_grid"]
    )
    assert job.sheet_data("native")["display_grid"] == "native_pixels"
    assert (
        "working_grid" not in job.sheets["native"].binding["native"]
    )  # existing native session binding unchanged
    session = cr.ReviewSession(job, tmp_path / "s")
    try:
        session.decide(
            revision=0, key="legacy/main/1", state="confirmed", value_verified=False
        )
        result = session.export(revision=1)
        got = gpd.read_file(
            session.path / result["directory"] / "legacy/main_confirmed_assisted.gpkg"
        )
        source = gpd.read_file(paths["main"])
        assert (
            got.crs is None and got.geometry.iloc[0].wkb == source.geometry.iloc[0].wkb
        )
        assert np.isnan(got.Z_mGal.iloc[0]) and got.ValueReview.iloc[0] == "unknown"
    finally:
        session.close()
    assert _hashes([mp, *paths.values(), *native_paths.values()]) == before


@pytest.mark.parametrize("bad", ["warning", "maxdim", "rectified", "claim"])
def test_unsupported_legacy_pixel_grid_blocked_retains_all_candidates(tmp_path, bad):
    legacy, paths, _ = _legacy_resampled_pixel_sheet(tmp_path)
    doc = json.loads(paths["report"].read_text())
    report = doc["maps"][0]
    if bad == "warning":
        report["warnings"] = ["Raster resampled from 65×64 to 32×32; affine adjusted"]
    elif bad == "maxdim":
        report["requested_max_dimension"] = 31
    elif bad == "rectified":
        report["rectified"] = True
    else:
        report["crs"] = "EPSG:32631"
    paths["report"].write_text(json.dumps(doc))
    legacy["sha256"]["report"] = file_hash(paths["report"])
    native, _ = make_sheet(tmp_path, "native", "pixel_only")
    job = cr.ReviewJob(manifest(tmp_path, [legacy, native]))
    assert (
        len(job.candidates) == 4
        and job.sheets["legacy"].blocked
        and job.sheets["legacy"].image is None
    )
    assert (
        not job.sheets["native"].blocked
        and job.sheet_data("legacy")["display_grid"] == "blocked"
    )
    assert all(c["points"] is None for c in job.sheets["legacy"].candidates)
    session = cr.ReviewSession(job, tmp_path / "s")
    try:
        with pytest.raises(ValueError, match="Blocked"):
            session.decide(
                revision=0, key="legacy/main/1", state="confirmed", value_verified=False
            )
        out = session.export(revision=0)
        assert out["counts"]["pending"] == 4
        got = gpd.read_file(
            session.path / out["directory"] / "legacy/main_pending_review_only.gpkg"
        )
        assert (
            got.geometry.iloc[0].wkb
            == gpd.read_file(paths["main"]).geometry.iloc[0].wkb
        )
    finally:
        session.close()


def test_resampled_world_source_still_refused(tmp_path):
    item, paths = make_sheet(tmp_path, "world")
    doc = json.loads(paths["report"].read_text())
    doc["maps"][0]["resampled"] = True
    paths["report"].write_text(json.dumps(doc))
    item["sha256"]["report"] = file_hash(paths["report"])
    with pytest.raises(ValueError):
        cr.ReviewJob(manifest(tmp_path, [item]))
