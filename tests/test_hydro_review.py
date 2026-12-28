"""Local interval evidence uses exact HydroOverlay sample cells, not whole-line classification."""

import hashlib
import json

import geopandas as gpd
import pytest
from pyproj import CRS
from shapely.geometry import LineString
from shapely.ops import substring

from gravdigitizer.apply_values import layer_fingerprint
from gravdigitizer.cli import main
from gravdigitizer.hydro_overlay import HydroOverlay
from gravdigitizer.hydro_review import aligned_intervals, create_hydro_review


@pytest.fixture
def lines():
    p = LineString([(0, 0), (6000, 0)])
    parts = [
        ("a", LineString([(1900, 20), (2500, 20)])),
        ("b", LineString([(4000, 20), (4500, 20)])),
    ]
    return p, parts


def test_two_local_runs_in_long_parent_and_exact_existing_counts(lines):
    p, parts = lines
    old = p.wkb
    overlay = HydroOverlay(parts, metric_crs=32631)
    ev = overlay.match(p, geometry_crs=32631)
    runs = aligned_intervals(overlay, p, 32631)
    assert not ev.review_recommended and len(runs) == 2
    assert p.wkb == old
    assert all(x["parent_aligned_fraction"] == ev.coverage for x in runs)
    assert all(x["parent_longest_run_m"] == ev.max_run_m for x in runs)
    assert all(
        x["geometry"].wkb == substring(p, x["start_m"], x["end_m"]).wkb for x in runs
    )
    assert [json.loads(x["matched_hydro"]) for x in runs] == [["a"], ["b"]]
    assert sum(x["interval_length_m"] for x in runs) == pytest.approx(
        ev.coverage * p.length
    )
    assert runs[0]["end_m"] < runs[1]["start_m"]


def test_perpendicular_and_short_crossing_no_sustained_evidence():
    o = HydroOverlay(
        [("a", LineString([(1000, -1000), (1000, 1000)]))], metric_crs=32631
    )
    assert aligned_intervals(o, LineString([(0, 0), (2000, 0)]), 32631) == []
    o = HydroOverlay([("a", LineString([(0, 0), (25, 0)]))], metric_crs=32631)
    assert aligned_intervals(o, LineString([(0, 0), (2000, 0)]), 32631) == []


def test_parent_start_and_end_preserved():
    o = HydroOverlay(
        [
            ("a", LineString([(0, 0), (500, 0)])),
            ("b", LineString([(1500, 0), (2000, 0)])),
        ],
        metric_crs=32631,
    )
    p = LineString([(0, 0), (2000, 0)])
    a, b = aligned_intervals(o, p, 32631)
    assert a["start_m"] == 0 and b["end_m"] == p.length
    assert (
        a["geometry"].coords[0] == p.coords[0]
        and b["geometry"].coords[-1] == p.coords[-1]
    )


def _files(tmp_path, lines, *, candidate_crs=32631):
    p, parts = lines
    s, h = tmp_path / "c.gpkg", tmp_path / "h.gpkg"
    gpd.GeoDataFrame(
        {"Id": [37], "Z_mGal": [-38.5]}, geometry=[p], crs=candidate_crs
    ).to_file(s, layer="contours", driver="GPKG")
    gpd.GeoDataFrame(
        {"osm_id": [i for i, g in parts]}, geometry=[g for i, g in parts], crs=32631
    ).to_file(h, layer="waterways", driver="GPKG")
    return s, h


def test_cli_fresh_provenance_no_parent_or_Z_changed(tmp_path, lines):
    s, h = _files(tmp_path, lines)
    fp = layer_fingerprint(s), layer_fingerprint(h)
    d = tmp_path / "evidence.gpkg"
    assert (
        main(
            [
                "hydro-review",
                "--input",
                str(s),
                "--hydro-layer",
                str(h),
                "--output",
                str(d),
                "--metric-crs",
                "EPSG:32631",
            ]
        )
        == 0
    )
    assert fp == (layer_fingerprint(s), layer_fingerprint(h))
    row = gpd.read_file(s).iloc[0]
    out = gpd.read_file(d)
    assert len(out) == 2 and out.parent_id.tolist() == [37, 37]
    assert "Z_mGal" not in out.columns and row.Z_mGal == -38.5
    assert set(out.review_only) == {1} and set(out.geo_status) == {
        "not_independently_verified"
    }
    assert set(out.parent_wkb_sha256) == {hashlib.sha256(row.geometry.wkb).hexdigest()}
    assert set(out.candidate_fingerprint) == {fp[0]} and set(out.hydro_fingerprint) == {
        fp[1]
    }
    assert CRS(out.crs) == CRS.from_epsg(32631)
    assert all(
        r.geometry.wkb == substring(row.geometry, r.start_m, r.end_m).wkb
        for r in out.itertuples()
    )
    report = json.loads(d.with_suffix(".gpkg.review.json").read_text())
    assert report["output_fingerprint"] == layer_fingerprint(d)
    assert (
        report["parents_with_intervals"] == 1
        and not report["z_assigned"]
        and not report["classification_changed"]
    )
    with pytest.raises(FileExistsError):
        create_hydro_review(s, h, d, metric_crs=32631)
    with pytest.raises(ValueError, match="separate"):
        create_hydro_review(s, h, s, metric_crs=32631)
    assert fp == (layer_fingerprint(s), layer_fingerprint(h))


def test_empty_output_has_layer_and_provenance(tmp_path, lines):
    s, h = _files(tmp_path, lines)
    d = tmp_path / "empty.gpkg"
    report = create_hydro_review(s, h, d, metric_crs=32631, min_run_m=2000)
    assert report["interval_count"] == 0 and gpd.read_file(d).empty
    assert CRS(gpd.read_file(d).crs) == CRS.from_epsg(32631)


@pytest.mark.parametrize("metric", [4326, 3857, 2263])
def test_invalid_metric_refused(tmp_path, lines, metric):
    s, h = _files(tmp_path, lines)
    d = tmp_path / "bad.gpkg"
    with pytest.raises(ValueError):
        create_hydro_review(s, h, d, metric_crs=metric)
    assert not d.exists()


def test_missing_candidate_crs_and_bad_geometry(tmp_path, lines):
    s, h = _files(tmp_path, lines, candidate_crs=None)
    d = tmp_path / "bad.gpkg"
    # Undefined CRS in GPKG can appear as an engineering/local CRS with no safe transformation.
    with pytest.raises(ValueError):
        create_hydro_review(s, h, d, metric_crs=32631)
    assert not d.exists()
    o = HydroOverlay(lines[1], metric_crs=32631)
    with pytest.raises(ValueError, match="2D LineString"):
        aligned_intervals(o, LineString([(0, 0, 1), (1000, 0, 2)]), 32631)


def test_sidecar_collision(tmp_path, lines):
    s, h = _files(tmp_path, lines)
    d = tmp_path / "fresh.gpkg"
    report = d.with_suffix(".gpkg.review.json")
    report.write_text("existing")
    with pytest.raises(FileExistsError):
        create_hydro_review(s, h, d, metric_crs=32631)
    assert report.read_text() == "existing" and not d.exists()
