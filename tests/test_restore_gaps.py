import csv
import hashlib
import json

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString

from gravdigitizer.apply_values import layer_fingerprint
from gravdigitizer.cli import main
from gravdigitizer.georef import load_raster
from gravdigitizer.restore_gaps import file_hash, geometry_hash, row_hash


def fixture(
    tmp_path,
    *,
    conflict=False,
    crossing=False,
    unmasked_crossing=False,
    external_gcps=False,
):
    raw = tmp_path / "scan.tif"
    aff = from_origin(100000, 7000000, 5, 5)
    crs = "EPSG:28420"
    with rasterio.open(
        raw,
        "w",
        driver="GTiff",
        width=128,
        height=128,
        count=1,
        dtype="uint8",
        transform=from_origin(200000, 7000000, 5, 5) if external_gcps else aff,
        crs=crs,
    ) as ds:
        ds.write(np.full((128, 128), 255, dtype=np.uint8), 1)

    def world(p):
        return aff * (p[0] + 0.5, p[1] + 0.5)

    def line(points):
        return LineString([world(p) for p in points])

    # Second parent reversed: actual endpoint is end, not start.
    geoms = [
        line([(10, 50), (20, 50), (35, 50)]),
        line([(100, 50), (80, 50), (65, 50)]),
        line([(5, 90), (30, 90)]),
    ]

    def vector(name, ids, geometries, values):
        p = tmp_path / (name + ".gpkg")
        gpd.GeoDataFrame(
            {
                "Id": ids,
                "Z_mGal": np.asarray(values, dtype=float),
                "Method": ["unassigned"] * len(ids),
                "LConf": [0.0] * len(ids),
                "Conf": [0.9] * len(ids),
            },
            geometry=geometries,
            crs=crs,
        ).to_file(p, index=False)
        return p

    main_path = vector(
        "main", [2, 5, 8], geoms, [-40 if conflict else np.nan, np.nan, -31.0]
    )
    review_geom = (
        line([(50, 40), (50, 60)]) if crossing else line([(10, 100), (30, 100)])
    )
    review_path = vector("review", [1], [review_geom], [np.nan])
    audit_geoms = geoms[:2]
    audit_ids = [10, 21]
    if unmasked_crossing:
        audit_geoms += [line([(50, 20), (50, 80)])]
        audit_ids += [99]
    audit_path = vector("unmasked", audit_ids, audit_geoms, [np.nan] * len(audit_ids))
    fps = {
        k: layer_fingerprint(v)
        for k, v in (
            ("main", main_path),
            ("review", review_path),
            ("unmasked", audit_path),
        )
    }
    report_path = tmp_path / "report.json"
    r = {
        "input": str(raw),
        "status": "completed",
        "coordinate_space": "world",
        "rectified": False,
        "resampled": False,
        "georef_approximate": False,
        "source_fingerprints": {k: fps[k] for k in ("main", "review")},
        "gap_ocr_review": {"unmasked_fingerprint": fps["unmasked"]},
        "width": 128,
        "height": 128,
        "transform": list(aff)[:6],
        "crs": crs,
        "output_crs": crs,
    }
    controls = tmp_path / "saved_controls.json"
    if external_gcps:
        controls.write_text(
            json.dumps(
                [
                    [col, row, *world((col, row))]
                    for col, row in [(0, 0), (127, 0), (0, 127), (127, 127)]
                ]
            )
        )
        r.update(
            gcp_input_count=4,
            gcp_input_source=str(controls),
            georef_source="explicit_gcps",
            gcp_rmse_native_units=0.0,
        )
    report_path.write_text(json.dumps({"maps": [r]}))
    csv_path = tmp_path / "gap.csv"
    row = {
        "proposal_index": "0",
        "source_raster": raw.name,
        "unmasked_fingerprint": fps["unmasked"],
        "coordinate_space": "working_pixel_centers_x_col_y_row",
        "status": "added_review_candidate",
        "review_only": "True",
        "working_width": "128",
        "working_height": "128",
        "unmasked_Id_a": "10",
        "unmasked_Id_b": "21",
        "endpoint_a_px": "[35,50]",
        "endpoint_b_px": "[65,50]",
        "crop_bbox_px": "[30,40,70,60]",
        "gap_length_px": "30",
    }
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    textmask = tmp_path / "textmask.png"
    textmask.write_bytes(b"synthetic immutable mask")
    source = {
        "sheet": "synthetic_sheet",
        "raster": raw.name,
        "paths": {
            "raster": raw.name,
            "main": main_path.name,
            "review": review_path.name,
            "unmasked": audit_path.name,
            "report": report_path.name,
            "gap_csv": csv_path.name,
            "textmask": textmask.name,
        },
        "raw_raster_sha256": file_hash(raw),
        "source_sidecar_hashes": {},
        "working_raster_sha256": hashlib.sha256(
            load_raster(raw).image.tobytes()
        ).hexdigest(),
        "working_width": 128,
        "working_height": 128,
        "coordinate_space": row["coordinate_space"],
        "working_affine": list(aff)[:6],
        "working_crs_wkt": crs,
        "output_crs_wkt": crs,
        "rectified": False,
        "resampled": False,
        "run_report_sha256": file_hash(report_path),
        "gap_csv_sha256": file_hash(csv_path),
        "textmask_sha256": file_hash(textmask),
        **{k + "_fingerprint": v for k, v in fps.items()},
    }
    if external_gcps:
        source["paths"]["gcps"] = controls.name
        source["gcp_sha256"] = file_hash(controls)
    approval = {
        "proposal_index": 0,
        "gap_row_sha256": row_hash(row),
        "unmasked": [
            {"Id": 10, "endpoint_xy_px": [35, 50]},
            {"Id": 21, "endpoint_xy_px": [65, 50]},
        ],
        "parents": [
            {
                "layer": "main",
                "Id": i,
                "endpoint_side": "end",
                "endpoint_xy_px": p,
                "endpoint_xy_world": world(p),
                "geometry_sha256": geometry_hash(g),
                "correspondence_note": "synthetic continuation",
            }
            for i, p, g in [(2, [35, 50], geoms[0]), (5, [65, 50], geoms[1])]
        ],
        "connector": {
            "points_xy_px": [[35, 50], [50, 50], [65, 50]],
            "label_polygon_xy_px": [[34, 45], [66, 45], [66, 55], [34, 55]],
            "max_reviewed_length_px": 30,
            "evidence_note": "synthetic gap corridor",
        },
        "review": {
            "geometry_approved": True,
            "whole_features_verified_gravity": True,
            "signed_value_approved": True,
            "approved_value": "-38.5",
            "raw_text_reviewed": "385",
            "reviewer": "synthetic test",
            "reviewed_at_utc": "2026-01-01T00:00:00Z",
            "note": "synthetic, never real approval",
            "calibration": {
                "unsigned_sign": -1,
                "implicit_decimal_places": 1,
                "label_step_mgal": 0.5,
                "label_range_mgal": [-50, -20],
                "legend_evidence": "synthetic legend",
            },
        },
    }
    plan = {
        "schema_version": "gravdigitizer.restore-gap.v1",
        "operation": "restore_reviewed_gaps",
        "example_only": False,
        "source": source,
        "approvals": [approval],
    }
    return plan, main_path, review_path, audit_path, geoms, world


def run(tmp_path, plan):
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(plan))
    return main(
        ["apply-gap-restorations", str(p), "--output", str(tmp_path / "new.gpkg")]
    )


def test_restores_only_explicit_endpoints(tmp_path):
    plan, main_path, review_path, audit_path, geoms, world = fixture(tmp_path)
    assert run(tmp_path, plan) == 0
    out = gpd.read_file(tmp_path / "new.gpkg").set_index("Id")
    assert set(out.index) == {8, 9}
    assert out.loc[8].geometry.wkb == geoms[2].wkb
    assert out.loc[8].Z_mGal == -31
    assert out.loc[9].Z_mGal == -38.5
    assert out.loc[9].Method == "manual_gap_restore"
    assert list(out.loc[9].geometry.coords) == [
        *geoms[0].coords,
        world([50, 50]),
        *list(geoms[1].coords)[::-1],
    ]
    for k, path in [
        ("main", main_path),
        ("review", review_path),
        ("unmasked", audit_path),
    ]:
        assert layer_fingerprint(path) == plan["source"][k + "_fingerprint"]
    audit = json.loads((tmp_path / "new.gap_restored.json").read_text())
    assert audit["lineage"][0]["parent_ids"] == [2, 5]


@pytest.mark.parametrize(
    "kind",
    [
        "conflict",
        "crossing",
        "unmasked_crossing",
        "stale",
        "duplicate",
        "unapproved",
        "unsigned",
        "bad_hash",
        "raw_sign_conflict",
        "wrong_side",
        "oversize",
        "existing_output",
        "stale_report",
    ],
)
def test_invalid_plan_has_no_partial_write(tmp_path, kind):
    plan, *_ = fixture(
        tmp_path,
        **{kind: True} if kind in {"conflict", "crossing", "unmasked_crossing"} else {},
    )
    a = plan["approvals"][0]
    if kind == "stale":
        plan["source"]["raw_raster_sha256"] = "wrong"
    elif kind == "duplicate":
        plan["approvals"].append(a.copy())
    elif kind == "unapproved":
        a["review"]["whole_features_verified_gravity"] = False
    elif kind == "unsigned":
        a["review"]["approved_value"] = "38.5"
    elif kind == "raw_sign_conflict":
        a["review"]["raw_text_reviewed"] = "+385"
    elif kind == "bad_hash":
        a["parents"][0]["geometry_sha256"] = "wrong"
    elif kind == "wrong_side":
        a["parents"][0]["endpoint_side"] = "start"
    elif kind == "oversize":
        a["connector"]["max_reviewed_length_px"] = 10
    elif kind == "existing_output":
        (tmp_path / "new.gpkg").write_bytes(b"existing")
    elif kind == "stale_report":
        (tmp_path / "report.json").write_text("{}")
    assert run(tmp_path, plan) == 2
    assert not (tmp_path / "new.gap_restored.json").exists()
    if kind == "existing_output":
        assert (tmp_path / "new.gpkg").read_bytes() == b"existing"
    else:
        assert not (tmp_path / "new.gpkg").exists()


def test_external_saved_gcps_restore_exact_native_coordinates(tmp_path):
    plan, main_path, *_ = fixture(tmp_path, external_gcps=True)
    assert run(tmp_path, plan) == 0
    audit = json.loads((tmp_path / "new.gap_restored.json").read_text())
    assert audit["source"]["gcps"] == plan["source"]["gcp_sha256"]
    assert layer_fingerprint(main_path) == plan["source"]["main_fingerprint"]


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "stale",
        "changed_affine",
        "wrong_name",
        "wrong_count",
        "inline",
        "wrong_report_digest",
        "wrong_crs",
    ],
)
def test_external_saved_gcps_rejected_safely(tmp_path, kind):
    plan, *_ = fixture(tmp_path, external_gcps=True)
    source = plan["source"]
    path = tmp_path / source["paths"]["gcps"]
    report_path = tmp_path / source["paths"]["report"]
    report = json.loads(report_path.read_text())
    r = report["maps"][0]
    if kind == "missing":
        source["paths"].pop("gcps")
        source.pop("gcp_sha256")
    elif kind == "stale":
        path.write_text(path.read_text() + " ")
    elif kind == "changed_affine":
        rows = json.loads(path.read_text())
        rows[0][2] += 100
        path.write_text(json.dumps(rows))
        source["gcp_sha256"] = file_hash(path)
    elif kind == "wrong_name":
        altered = tmp_path / "other_controls.json"
        altered.write_bytes(path.read_bytes())
        source["paths"]["gcps"] = altered.name
    elif kind == "wrong_count":
        r["gcp_input_count"] = 3
    elif kind == "inline":
        r["gcp_input_source"] = "inline"
    elif kind == "wrong_report_digest":
        r["gcp_input_sha256"] = "a" * 64
    elif kind == "wrong_crs":
        source["working_crs_wkt"] = "EPSG:28419"
    report_path.write_text(json.dumps(report))
    source["run_report_sha256"] = file_hash(report_path)
    assert run(tmp_path, plan) == 2
    assert not (tmp_path / "new.gpkg").exists()
    assert not (tmp_path / "new.gap_restored.json").exists()


def test_extraneous_gcps_refused_for_native_metadata_run(tmp_path):
    plan, *_ = fixture(tmp_path)
    path = tmp_path / "controls.json"
    path.write_text("[]")
    plan["source"]["paths"]["gcps"] = path.name
    plan["source"]["gcp_sha256"] = file_hash(path)
    assert run(tmp_path, plan) == 2
    assert not (tmp_path / "new.gpkg").exists()


def test_missing_historical_gcp_proof_rejected(tmp_path):
    plan, *_ = fixture(tmp_path, external_gcps=True)
    s = plan["source"]
    report_path = tmp_path / s["paths"]["report"]
    report = json.loads(report_path.read_text())
    report["maps"][0]["gcp_input_source"] = str(
        tmp_path / "gone" / "saved_controls.json"
    )
    report_path.write_text(json.dumps(report))
    s["run_report_sha256"] = file_hash(report_path)
    assert run(tmp_path, plan) == 2
    assert not (tmp_path / "new.gpkg").exists()


def test_new_report_digest_permits_exact_moved_gcp_file(tmp_path):
    plan, *_ = fixture(tmp_path, external_gcps=True)
    s = plan["source"]
    report_path = tmp_path / s["paths"]["report"]
    report = json.loads(report_path.read_text())
    report["maps"][0]["gcp_input_source"] = str(
        tmp_path / "gone" / "saved_controls.json"
    )
    report["maps"][0]["gcp_input_sha256"] = s["gcp_sha256"]
    report_path.write_text(json.dumps(report))
    s["run_report_sha256"] = file_hash(report_path)
    assert run(tmp_path, plan) == 0


def test_same_affine_checkerboard_controls_different_rmse_rejected(tmp_path):
    plan, *_ = fixture(tmp_path, external_gcps=True)
    s = plan["source"]
    controls = tmp_path / s["paths"]["gcps"]
    rows = json.loads(controls.read_text())
    for row, delta in zip(rows, [100, -100, -100, 100]):
        row[2] += delta
    controls.write_text(json.dumps(rows))
    s["gcp_sha256"] = file_hash(controls)
    assert run(tmp_path, plan) == 2
    assert not (tmp_path / "new.gpkg").exists()


def test_gcp_parser_digest_must_match_bound_bytes(tmp_path, monkeypatch):
    from gravdigitizer import pipeline

    plan, *_ = fixture(tmp_path, external_gcps=True)
    original = pipeline.load_gcps_with_hash

    def changed(path):
        gcps, _ = original(path)
        return gcps, "a" * 64

    monkeypatch.setattr(pipeline, "load_gcps_with_hash", changed)
    assert run(tmp_path, plan) == 2
    assert not (tmp_path / "new.gpkg").exists()


@pytest.mark.parametrize("delta,expected", [(5e-9, 0), (1e-3, 2)])
def test_recomputed_affine_rounding_only(tmp_path, monkeypatch, delta, expected):
    from dataclasses import replace

    from affine import Affine

    from gravdigitizer import restore_gaps

    plan, *_ = fixture(tmp_path, external_gcps=True)
    original = restore_gaps.load_raster

    def rounded(*args, **kwargs):
        raster = original(*args, **kwargs)
        a, b, c, d, e, f = tuple(raster.transform)[:6]
        geo = replace(raster.geo, transform=Affine(a, b, c + delta, d, e, f))
        return replace(raster, geo=geo)

    monkeypatch.setattr(restore_gaps, "load_raster", rounded)
    assert run(tmp_path, plan) == expected
    assert (tmp_path / "new.gpkg").exists() == (expected == 0)


def test_recomputed_affine_large_translation_ulp_guard():
    from gravdigitizer.restore_gaps import _recomputed_affine_matches

    expected = [6.37, 0.11, 19600128.89928506, 0.11, -6.38, 6975014.247135726]
    actual = expected.copy()
    actual[2] += 1.49e-8
    assert _recomputed_affine_matches(actual, expected)
    actual[2] += 1e-7
    assert not _recomputed_affine_matches(actual, expected)
    actual = expected.copy()
    actual[2] = float("nan")
    assert not _recomputed_affine_matches(actual, expected)
    huge = [1, 0, 1e12, 0, -1, 1e12]
    shifted = huge.copy()
    shifted[2] += np.spacing(huge[2])
    assert not _recomputed_affine_matches(shifted, huge)  # cap still applies
    assert not _recomputed_affine_matches([1, 0, float("inf"), 0, -1, 0], huge)
