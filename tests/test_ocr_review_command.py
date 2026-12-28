"""Standalone OCR never writes vectors/Z or silently trusts provisional labels."""

import csv
import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from gravdigitizer import rapid_ocr
from gravdigitizer.cli import main
from gravdigitizer.labels import LabelAnchor, load_label_anchors
from gravdigitizer.ocr_review import create_ocr_review
from gravdigitizer.review import create_review


@pytest.fixture
def scan(tmp_path):
    p = tmp_path / "scan.png"
    array = np.full((80, 90), 255, np.uint8)
    array[5:15, 20:25] = 0
    Image.fromarray(array).save(p)
    return p


@pytest.fixture
def fake_ocr(monkeypatch):
    calls = []

    def detector(image, **kwargs):
        calls.append((image.shape, kwargs))
        return [
            LabelAnchor(20, 10, -38.5, 0.9, "rapid_ocr_review", "-385"),
            LabelAnchor(22, 30, 0, 0.92, "rapid_ocr_unsigned", "000"),
        ]

    monkeypatch.setattr(rapid_ocr, "detect_rapid_review_anchors", detector)
    return calls


def test_cli_csv_review_preserves_provenance_and_unknown(tmp_path, scan, fake_ocr):
    before = scan.read_bytes()
    dst = tmp_path / "anchors.csv"
    code = main(
        [
            "ocr-review",
            str(scan),
            "--output",
            str(dst),
            "--max-groups",
            "500",
            "--roi",
            "0",
            "0",
            "70",
            "60",
            "--label-step",
            "0.5",
            "--implicit-decimal-places",
            "1",
        ]
    )
    assert code == 0 and len(fake_ocr) == 1
    shape, opts = fake_ocr[0]
    assert shape == (80, 90, 3) and opts["max_groups"] == 500
    assert opts["roi"] == (0, 0, 70, 60) and opts["unsigned_sign"] is None
    assert opts["value_step"] == 0.5 and opts["implicit_decimal_places"] == 1
    meta = json.loads(dst.with_suffix(".csv.review.json").read_text())
    assert meta["review_only"] and meta["anchor_count"] == 2
    assert meta["width"] == 90 and meta["height"] == 80
    assert meta["source_sha256"] == hashlib.sha256(before).hexdigest()
    with dst.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["text"] for r in rows] == ["-385", "000"]
    assert [r["sign_state"] for r in rows] == ["explicit", "unknown"]
    assert float(rows[1]["value"]) == 0
    assert scan.read_bytes() == before
    assert {p.name for p in tmp_path.iterdir()} == {
        "scan.png",
        "anchors.csv",
        "anchors.csv.review.json",
    }
    with pytest.raises(ValueError, match="provisional"):
        load_label_anchors(dst)
    assert (
        main(
            [
                "digitize",
                str(scan),
                "--output",
                str(tmp_path / "bad.gpkg"),
                "--allow-pixel",
                "--labels",
                str(dst),
            ]
        )
        == 1
    )
    assert not (tmp_path / "bad.gpkg").exists()
    html = tmp_path / "view.html"
    create_review(scan, html, max_dimension=None, existing_anchors=dst)
    assert "rapid_ocr_unsigned" in html.read_text()


def test_json_default_and_source_mismatch(tmp_path, scan, fake_ocr):
    dst = tmp_path / "anchors.json"
    create_ocr_review(scan, dst)
    assert fake_ocr[0][1]["max_groups"] == 200
    assert json.loads(dst.read_text())["anchors"][1]["review_only"] is True
    with pytest.raises(ValueError, match="provisional"):
        load_label_anchors(dst)
    create_review(
        scan, tmp_path / "view.html", max_dimension=None, existing_anchors=dst
    )
    with pytest.raises(ValueError, match="native pixels"):
        create_review(
            scan, tmp_path / "resampled.html", max_dimension=40, existing_anchors=dst
        )
    other = tmp_path / "other.png"
    Image.fromarray(np.full((80, 90), 255, np.uint8)).save(other)
    with pytest.raises(ValueError, match="exact source"):
        create_review(
            other, tmp_path / "wrong.html", max_dimension=None, existing_anchors=dst
        )


def test_empty_csv_keeps_marker_and_metadata(tmp_path, scan, monkeypatch):
    monkeypatch.setattr(rapid_ocr, "detect_rapid_review_anchors", lambda im, **kw: [])
    dst = tmp_path / "empty.csv"
    result = create_ocr_review(scan, dst)
    assert result["anchor_count"] == 0
    assert (
        json.loads(dst.with_suffix(".csv.review.json").read_text())["anchor_count"] == 0
    )
    with pytest.raises(ValueError, match="provisional"):
        load_label_anchors(dst)
    create_review(
        scan, tmp_path / "empty.html", max_dimension=None, existing_anchors=dst
    )
    dst.with_suffix(".csv.review.json").unlink()
    with pytest.raises(FileNotFoundError):
        create_review(
            scan, tmp_path / "missing.html", max_dimension=None, existing_anchors=dst
        )


@pytest.mark.parametrize("budget", [0, -1, 1001, True, 2.5])
def test_invalid_budget_refused_before_ocr(tmp_path, scan, fake_ocr, budget):
    with pytest.raises(ValueError, match="max_groups"):
        create_ocr_review(scan, tmp_path / "a.csv", max_groups=budget)
    assert not fake_ocr and not (tmp_path / "a.csv").exists()


@pytest.mark.parametrize("suffix", [".csv", ".json"])
def test_collision_no_overwrite(tmp_path, scan, fake_ocr, suffix):
    dst = tmp_path / ("a" + suffix)
    dst.write_text("existing")
    with pytest.raises(FileExistsError):
        create_ocr_review(scan, dst)
    assert dst.read_text() == "existing" and not fake_ocr
    dst.unlink()
    if suffix == ".csv":
        sidecar = dst.with_suffix(".csv.review.json")
        sidecar.write_text("existing sidecar")
        with pytest.raises(FileExistsError):
            create_ocr_review(scan, dst)
        assert sidecar.read_text() == "existing sidecar" and not dst.exists()
        assert not fake_ocr


def test_native_csv_tampered_is_not_reviewable(tmp_path, scan, fake_ocr):
    dst = tmp_path / "a.csv"
    create_ocr_review(scan, dst)
    dst.write_bytes(dst.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="differs from its provenance"):
        create_review(
            scan, tmp_path / "wrong.html", max_dimension=None, existing_anchors=dst
        )


def test_invalid_calibration_no_output(tmp_path, scan):
    dst = tmp_path / "a.csv"
    assert (
        main(["ocr-review", str(scan), "--output", str(dst), "--label-step", "0"]) == 2
    )
    assert not dst.exists() and not dst.with_suffix(".csv.review.json").exists()
    assert (
        main(
            [
                "ocr-review",
                str(scan),
                "--output",
                str(dst),
                "--roi",
                "0",
                "0",
                "900",
                "900",
            ]
        )
        == 2
    )
    assert not dst.exists()


def test_source_mutation_during_inference_refused(tmp_path, scan, monkeypatch):
    def detector(image, **kwargs):
        scan.write_bytes(scan.read_bytes() + b"external change")
        return []

    monkeypatch.setattr(rapid_ocr, "detect_rapid_review_anchors", detector)
    dst = tmp_path / "a.json"
    with pytest.raises(ValueError, match="changed during"):
        create_ocr_review(scan, dst)
    assert not dst.exists()
