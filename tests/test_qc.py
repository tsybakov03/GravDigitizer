import json

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point

from gravdigitizer.qc import audit_contours


def test_audit_flags_read_only_and_serializable():
    geometries = [
        LineString([(0, 0), (100, 0)]),
        LineString([(100, 0), (0, 0)]),
        LineString([(0, 5), (100, 5)]),
        LineString([(50, -10), (50, 20)]),
        LineString([(200, 0), (220, 20), (200, 20), (220, 0)]),
        Point(100, 100),
        None,
    ]
    frame = gpd.GeoDataFrame(
        {
            "Id": [1, 1, 3, 4, 5, 6, 7],
            "Z_mGal": [None, 0, 1, 2, 3, 4, 5],
            "Conf": [0.2, 1, 0.7, 0.8, 1.2, 0.8, 0.8],
            "Sheet": ["1"] * 5 + ["2"] * 2,
        },
        geometry=geometries,
        crs="EPSG:28420",
    )
    report = audit_contours(frame, expected_sheets=["1", "3"])
    counts = report["flag_counts"]
    assert counts["duplicate_id"] == counts["exact_duplicate_geometry"] == 2
    assert counts["near_coincident"] == 3
    assert counts["non_simple_line"] == counts["invalid_Conf"] == 1
    assert counts["missing_or_empty_geometry"] == counts["non_line_geometry"] == 1
    assert counts["low_confidence"] == counts["short_line"] == 1
    assert counts["crossing"] == 4
    assert report["null_count"]["Z_mGal"] == 1  # zero is known
    assert report["missing_expected_sheets"] == ["3"]
    assert report["unexpected_sheets"] == ["2"]
    assert len(frame) == 7 and frame.Id.tolist() == [1, 1, 3, 4, 5, 6, 7]
    json.dumps(report, allow_nan=False)


def test_no_metric_distance_claim_in_pixel_or_geographic():
    for crs in [None, "EPSG:4326"]:
        frame = gpd.GeoDataFrame(
            {"Z_mGal": [None]}, geometry=[LineString([(0, 0), (1, 1)])], crs=crs
        )
        report = audit_contours(frame)
        assert not report["metric_projected"]
        assert report["length_m"] is None
        assert report["missing_fields"] == ["Id"]
        assert "short_line" not in report["flag_counts"]


def test_optional_near_check_and_threshold_validation():
    frame = gpd.GeoDataFrame(
        {"Id": [1, 2], "Z_mGal": [None, None]},
        geometry=[LineString([(0, 0), (100, 0)]), LineString([(0, 1), (100, 1)])],
        crs="EPSG:28420",
    )
    assert not audit_contours(frame, near_distance_m=0)["near_coincident_pairs"]
    with pytest.raises(ValueError):
        audit_contours(frame, short_length_m=100, long_length_m=10)
