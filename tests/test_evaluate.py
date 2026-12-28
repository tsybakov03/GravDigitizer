"""Tolerance metrics on controlled examples."""

from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import LineString, box

from gravdigitizer.evaluate import evaluate_contours
from gravdigitizer.export import ContourFeature, export_contours


def _frame(lines, values, crs="EPSG:3857"):
    return gpd.GeoDataFrame(
        {"Z_mGal": values}, geometry=[LineString(x) for x in lines], crs=crs
    )


def test_known_match_label_and_geometry():
    ref = _frame([[(0, 0), (100, 0)]], [0.0])
    pred = _frame([[(0, 2), (100, 2)]], [0.0])
    metric = evaluate_contours(pred, ref, tolerance_m=3)
    assert metric["precision"] == pytest.approx(1.0)
    assert metric["recall"] == pytest.approx(1.0)
    assert metric["label_f1"] == pytest.approx(1.0)
    assert metric["label_accuracy_matched"] == pytest.approx(1.0)


def test_spatial_match_not_label_match():
    ref = _frame([[(0, 0), (100, 0)]], [350.0])
    pred = _frame([[(0, 0), (100, 0)]], [345.0])
    metric = evaluate_contours(pred, ref, tolerance_m=1)
    assert metric["f1"] == 1
    assert metric["label_precision"] == 0
    assert metric["label_recall"] == 0
    assert metric["label_accuracy_matched"] == 0


def test_unlabeled_contour_not_zero():
    ref = _frame([[(0, 0), (100, 0)]], [0.0])
    pred = _frame([[(0, 0), (100, 0)]], [None])
    metric = evaluate_contours(pred, ref, tolerance_m=1)
    assert metric["f1"] == 1
    assert metric["prediction_label_coverage"] == 0
    assert metric["label_precision"] is None
    assert metric["label_accuracy_matched"] is None
    assert metric["label_recall"] == 0
    assert metric["prediction_unlabeled_length_m"] == 100


def test_duplicate_coverage_not_over_counted():
    ref = _frame([[(0, 0), (100, 0)], [(0, 1), (100, 1)]], [10, 10])
    pred = _frame([[(0, 0), (100, 0)]], [10])
    metric = evaluate_contours(pred, ref, tolerance_m=2)
    assert metric["precision"] == pytest.approx(1)
    assert metric["label_precision"] == pytest.approx(1)
    assert metric["prediction_matched_length_m"] == pytest.approx(100)


def test_explicit_clip_vs_partial_reference_proxy():
    ref = _frame([[(0, 0), (100, 0)]], [10.0])
    pred = _frame([[(0, 0), (100, 0)], [(500, 500), (600, 500)]], [10.0, 50.0])
    metric = evaluate_contours(pred, ref, tolerance_m=1)
    assert metric["precision"] == pytest.approx(0.5)
    assert metric["reference_envelope_precision"] == pytest.approx(1)
    assert metric["reference_completeness_assumed"] is False
    partial = evaluate_contours(pred, ref, tolerance_m=1, clip_to=box(0, -5, 50, 5))
    assert partial["reference_coverage_fraction"] == pytest.approx(0.5)
    assert partial["prediction_length_m"] == pytest.approx(50)
    assert partial["precision"] == pytest.approx(1)
    assert partial["recall"] == pytest.approx(1)


def test_unknown_crs_rejected():
    ref = _frame([[(0, 0), (100, 0)]], [10.0])
    pred = _frame([[(0, 0), (100, 0)]], [10.0], crs=None)
    with pytest.raises(ValueError, match="known CRS"):
        evaluate_contours(pred, ref)
    result = evaluate_contours(pred, ref, prediction_crs="EPSG:3857")
    assert result["f1"] == 1


def test_no_input_reference_overlap_returns_null():
    ref = _frame([[(0, 0), (100, 0)]], [10.0])
    pred = _frame([[(300, 300), (400, 300)]], [10.0])
    result = evaluate_contours(pred, ref, clip_to=(200, 200, 500, 500))
    assert result["reference_length_m"] == 0
    assert result["recall"] is None
    assert result["precision"] == 0
    assert result["f1"] is None
    assert result["reference_envelope_precision"] is None


def test_reprojection_and_file_entrypoint(tmp_path: Path):
    ref = _frame([[(20330979, 6966932), (20331100, 6967100)]], [350], "EPSG:28420")
    transformed = ref.to_crs("EPSG:4326")
    ref_path = export_contours(
        tmp_path / "ref.shp", [ContourFeature(ref.geometry.iloc[0], 350)], crs=ref.crs
    )
    pred_path = export_contours(
        tmp_path / "pred.gpkg",
        [ContourFeature(transformed.geometry.iloc[0], 350)],
        crs=transformed.crs,
    )
    result = evaluate_contours(pred_path, ref_path, tolerance_m=1)
    assert result["f1"] == pytest.approx(1)
    assert result["label_f1"] == pytest.approx(1)


def test_explicit_value_encoding_scale():
    ref = _frame([[(0, 0), (100, 0)]], [385.0])
    pred = _frame([[(0, 0), (100, 0)]], [-38.5])
    result = evaluate_contours(pred, ref, tolerance_m=1)
    assert result["label_f1"] == 0
    scaled = evaluate_contours(pred, ref, tolerance_m=1, reference_value_scale=-0.1)
    assert scaled["label_f1"] == 1
    assert scaled["reference_value_scale"] == -0.1
    assert ref["Z_mGal"].iloc[0] == 385
    with pytest.raises(ValueError, match="nonzero"):
        evaluate_contours(pred, ref, reference_value_scale=0)


def test_explicit_value_fields_support_manual_reference_schema():
    pred = _frame([[(0, 0), (100, 0)]], [-35.0])
    ref = gpd.GeoDataFrame(
        {"dg": [350.0]},
        geometry=[LineString([(0, 0), (100, 0)])],
        crs="EPSG:3857",
    )

    result = evaluate_contours(
        pred,
        ref,
        reference_value_field="dg",
        reference_value_scale=-0.1,
    )

    assert result["reference_value_field"] == "dg"
    assert result["reference_value_scale"] == -0.1
    assert result["label_f1"] == pytest.approx(1.0)


def test_explicit_missing_value_field_is_rejected():
    pred = _frame([[(0, 0), (100, 0)]], [-35.0])
    ref = _frame([[(0, 0), (100, 0)]], [-35.0])

    with pytest.raises(ValueError, match="Reference value field 'missing' is missing"):
        evaluate_contours(pred, ref, reference_value_field="missing")
