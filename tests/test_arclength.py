"""Opt-in AM-01 support and production CLI regression."""

import json
import os
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from gravdigitizer import arclength
from gravdigitizer.evaluate import evaluate_contours


def _frame(lines, crs="EPSG:32631", values=None):
    if values is None:
        values = [0.0] * len(lines)
    return gpd.GeoDataFrame(
        {"Z_mGal": values}, geometry=[LineString(x) for x in lines], crs=crs
    )


def _score(pred, ref, **kwargs):
    return evaluate_contours(pred, ref, tolerance_m=2, arclength_spacing_m=5, **kwargs)[
        "arclength_match"
    ]


def test_opt_in_preserves_existing_columns_and_label_metrics():
    reference = _frame([[(0, 0), (100, 0)]], values=[350])
    prediction = _frame([[(0, 1), (100, 1)]], values=[-35])
    kwargs = {"tolerance_m": 2, "reference_value_scale": -0.1}
    old = evaluate_contours(prediction, reference, **kwargs)
    new = evaluate_contours(prediction, reference, arclength_spacing_m=5, **kwargs)
    newmetric = new.pop("arclength_match")
    assert old == new
    assert old["label_f1"] == 1
    assert newmetric["one_to_one"]["harmonic"] == 1
    assert newmetric["reference_completeness_assumed"] is False
    assert newmetric["metric_crs"] == "EPSG:32631"


def test_duplicate_prediction_does_not_double_its_support():
    line = [(0, 0), (100, 0)]
    m = _score(_frame([line, line]), _frame([line]))
    assert m["prediction"]["exact_duplicate_parts"] == 1
    assert m["prediction"]["samples"] == 40
    assert m["reference"]["samples"] == 20
    assert m["one_to_one"]["matched_samples"] == 20
    assert m["one_to_one"]["pred_support"] == pytest.approx(0.5)
    assert m["one_to_one"]["ref_support"] == 1
    assert m["many_to_one_spatial"]["pred_support"] == 1
    assert m["pred_tangent_support_lost_to_capacity"] == 20


def test_permutation_reversal_and_aligned_fragmentation():
    reference = _frame([[(0, 0), (100, 0)]])
    pred1 = _frame([[(0, 0), (50, 0)], [(50, 0), (100, 0)]])
    pred2 = _frame([[(100, 0), (50, 0)], [(50, 0), (0, 0)]])
    assert _score(pred1, reference) == _score(pred2, reference)
    assert _score(pred1, reference)["one_to_one"]["harmonic"] == 1
    assert _score(reference, reference)["one_to_one"]["harmonic"] == 1


def test_closed_ring_rotation_and_reversal():
    ring = [(0, 0), (100, 0), (100, 100), (0, 100), (0, 0)]
    reverse = [(100, 100), (100, 0), (0, 0), (0, 100), (100, 100)]
    m = _score(_frame([reverse]), _frame([ring]))
    assert m["one_to_one"]["matched_samples"] == 80
    assert m["one_to_one"]["harmonic"] == 1


def test_perpendicular_rejected_even_when_distance_matches():
    h = _frame([[(0, 0), (100, 0)]])
    v = _frame([[(52.5, -52.5), (52.5, 47.5)]])
    m = _score(h, v)
    assert m["many_to_one_spatial"]["pred_points_with_support"] > 0
    assert m["one_to_one"]["matched_samples"] == 0
    assert m["one_to_one"]["harmonic"] == 0


def test_no_match_empty_and_short():
    ref = _frame([[(0, 0), (100, 0)]])
    pred = _frame([[(0, 20), (100, 20)]])
    assert _score(pred, ref)["one_to_one"]["matched_samples"] == 0
    got = _score(_frame([]), ref)["one_to_one"]
    assert got["pred_support"] is None
    assert got["ref_support"] == 0
    assert got["harmonic"] == 0
    assert _score(_frame([]), _frame([]))["one_to_one"]["harmonic"] is None
    short = _frame([[(0, 0), (1, 0)]])
    assert _score(short, ref)["prediction"]["unsampled_positive_parts"] == 1


@pytest.mark.parametrize("spacing", [0, -1, np.inf, np.nan])
def test_bad_spacing(spacing):
    f = _frame([[(0, 0), (100, 0)]])
    with pytest.raises(ValueError, match="spacing"):
        evaluate_contours(f, f, arclength_spacing_m=spacing)


def test_angles_and_crs():
    f = _frame([[(0, 0), (100, 0)]])
    with pytest.raises(ValueError, match="explicit arclength spacing"):
        evaluate_contours(f, f, arclength_angle_deg=20)
    with pytest.raises(ValueError, match="angle"):
        _score(f, f, arclength_angle_deg=90)
    bad = _frame([[(0, 0), (100, 0)]], crs=None)
    with pytest.raises(ValueError, match="known CRS"):
        _score(f, bad)
    mercator = _frame([[(0, 0), (100, 0)]], crs="EPSG:3857")
    with pytest.raises(ValueError, match="local projected metre CRS"):
        _score(mercator, mercator)
    assert evaluate_contours(mercator, mercator)["f1"] == 1


def test_clipping_and_resource_refusal(monkeypatch):
    f = _frame([[(0, 0), (100, 0)]])
    assert _score(f, f, clip_to=(0, -1, 50, 1))["prediction"]["samples"] == 10
    monkeypatch.setattr(arclength, "MAX_SAMPLES", 10)
    with pytest.raises(ValueError, match="sample limit"):
        _score(f, f)
    monkeypatch.setattr(arclength, "MAX_SAMPLES", 100)
    monkeypatch.setattr(arclength, "MAX_SPATIAL_EDGES", 10)
    with pytest.raises(ValueError, match="adjacency limit"):
        _score(f, f)


def test_kdtree_batches_preserve_exact_result(monkeypatch):
    ref = _frame([[(0, 0), (100, 0)]])
    pred = _frame([[(0, 0), (100, 0)], [(0, 1), (100, 1)]])
    normal = _score(pred, ref)
    monkeypatch.setattr(arclength, "QUERY_BATCH", 2)
    monkeypatch.setattr(arclength, "PAIR_BATCH", 1)
    assert _score(pred, ref) == normal


def test_actual_cli_reports_optional_result(tmp_path):
    ref = _frame([[(0, 0), (100, 0)]])
    pred = _frame([[(0, 0), (100, 0)], [(0, 0), (100, 0)]])
    rfile, pfile, outfile = (
        tmp_path / n for n in ("ref.gpkg", "pred.gpkg", "out.json")
    )
    ref.to_file(rfile, driver="GPKG")
    pred.to_file(pfile, driver="GPKG")
    src = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(src), "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [
        sys.executable,
        "-m",
        "gravdigitizer",
        "evaluate",
        str(pfile),
        str(rfile),
        "--tolerance-m",
        "2",
        "--arclength-spacing-m",
        "5",
        "--arclength-angle-deg",
        "20",
        "--output",
        str(outfile),
    ]
    completed = subprocess.run(
        cmd, check=False, text=True, capture_output=True, env=env
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(outfile.read_text())
    assert result["arclength_match"]["one_to_one"]["pred_support"] == 0.5
    assert result["arclength_match"]["one_to_one"]["ref_support"] == 1
