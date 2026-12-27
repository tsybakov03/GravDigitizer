"""Synthetic end-to-end CLI checks; no private data fixtures."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.transform import from_origin

from gravdigitizer.cli import main
from gravdigitizer.pipeline import load_gcps


def _image(path: Path, georef=True):
    im = Image.new("L", (160, 140), 255)
    ImageDraw.Draw(im).line(
        [(20, 90), (42, 70), (64, 55), (85, 50), (100, 54), (130, 77)], fill=0, width=2
    )
    kwargs = (
        {"transform": from_origin(500000, 7000000, 10, 10), "crs": "EPSG:32650"}
        if georef
        else {}
    )
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=160,
        height=140,
        count=1,
        dtype="uint8",
        **kwargs,
    ) as dst:
        dst.write(np.array(im), 1)


def _summary(output):
    return json.loads(output.with_suffix(".report.json").read_text(encoding="utf8"))[
        "maps"
    ][0]


def test_manual_anchor_shapefile(tmp_path):
    src = tmp_path / "map.tif"
    _image(src)
    labels = tmp_path / "anchors.csv"
    labels.write_text("x,y,value\n85,50,325\n")
    out = tmp_path / "lines.shp"
    assert (
        main(
            [
                "digitize",
                str(src),
                "--output",
                str(out),
                "--labels",
                str(labels),
                "--no-auto-frame",
                "--keep-grid",
                "--preview",
                "--export-anchors",
            ]
        )
        == 0
    )
    frame = gpd.read_file(out)
    assert frame.crs.to_epsg() == 32650 and 325 in frame.Z_mGal.tolist()
    assert _summary(out)["labeled_count"] >= 1
    assert out.with_suffix(".anchors.csv").exists()
    with Image.open(out.with_suffix(".preview.png")) as im:
        assert im.size == (160, 140)


def test_unreferenced_policy(tmp_path):
    src = tmp_path / "unbound.tif"
    _image(src, False)
    out = tmp_path / "reject.shp"
    assert main(["digitize", str(src), "--output", str(out), "--no-ocr"]) == 1
    assert not out.exists() and _summary(out)["status"] == "skipped"
    out = tmp_path / "pixel.shp"
    assert (
        main(
            [
                "digitize",
                str(src),
                "--output",
                str(out),
                "--allow-pixel",
                "--keep-grid",
                "--no-auto-frame",
                "--no-ocr",
            ]
        )
        == 0
    )
    frame = gpd.read_file(out)
    assert frame.crs is None and len(frame) > 0 and frame.Z_mGal.isna().all()
    assert not out.with_suffix(".prj").exists()
    assert _summary(out)["coordinate_space"] == "pixel_centers_x_col_y_row"


def test_batch_isolates_failures(tmp_path):
    src = tmp_path / "maps"
    src.mkdir()
    _image(src / "valid.tif")
    _image(src / "unbound.tif", False)
    (src / "broken.tif").write_bytes(b"bad")
    (src / "sidecar.tif.aux.xml").write_text("not a raster")
    out = tmp_path / "out"
    assert (
        main(
            [
                "digitize",
                str(src),
                "--output",
                str(out),
                "--format",
                "gpkg",
                "--no-ocr",
                "--no-auto-frame",
                "--keep-grid",
            ]
        )
        == 1
    )
    assert (out / "valid.tif.gpkg").exists() and not (out / "unbound.tif.gpkg").exists()
    report = json.loads((out / "report.json").read_text())
    assert report["counts"] == {"failed": 1, "skipped": 1, "completed": 1}


def test_gcps_target_crs_evaluate(tmp_path):
    src = tmp_path / "unbound.tif"
    _image(src, False)
    gcps = tmp_path / "gcp.json"
    gcps.write_text(
        "[[0,0,500005,6999995],[100,0,501005,6999995],[0,100,500005,6998995]]"
    )
    assert len(load_gcps(gcps)) == 3
    out = tmp_path / "lines.gpkg"
    assert (
        main(
            [
                "digitize",
                str(src),
                "--output",
                str(out),
                "--gcps",
                str(gcps),
                "--crs",
                "EPSG:32650",
                "--target-crs",
                "EPSG:4326",
                "--no-ocr",
                "--no-auto-frame",
                "--keep-grid",
            ]
        )
        == 0
    )
    assert gpd.read_file(out).crs.to_epsg() == 4326
    metrics = tmp_path / "metrics.json"
    assert main(["evaluate", str(out), str(out), "--output", str(metrics)]) == 0
    assert json.loads(metrics.read_text())["recall"] == 1.0


def test_existing_output_preserved(tmp_path):
    src = tmp_path / "map.tif"
    _image(src)
    out = tmp_path / "already.shp"
    out.write_bytes(b"unchanged")
    assert main(["digitize", str(src), "--output", str(out), "--no-ocr"]) == 1
    assert out.read_bytes() == b"unchanged"


def test_uncalibrated_ocr_never_assigns_values(tmp_path, monkeypatch):
    from gravdigitizer import labels
    from gravdigitizer.labels import LabelAnchor

    src = tmp_path / "map.tif"
    _image(src)
    monkeypatch.setattr(
        labels,
        "detect_label_anchors",
        lambda *a, **k: [LabelAnchor(85, 50, 325, 0.95, "ocr")],
    )
    out = tmp_path / "candidates.shp"
    flags = ["--no-auto-frame", "--keep-grid", "--export-anchors"]
    assert main(["digitize", str(src), "--output", str(out), *flags]) == 0
    assert _summary(out)["label_detection"] == "ocr_candidates_only"
    assert _summary(out)["anchor_count"] == 1
    assert gpd.read_file(out).Z_mGal.isna().all()
    out = tmp_path / "calibrated.shp"
    assert (
        main(
            [
                "digitize",
                str(src),
                "--output",
                str(out),
                *flags,
                "--label-range",
                "300",
                "350",
                "--label-step",
                "5",
            ]
        )
        == 0
    )
    assert _summary(out)["label_detection"] == "ocr_calibrated"


def test_local_review_html_both_modes(tmp_path):
    src = tmp_path / "map.tif"
    _image(src)
    anchors = tmp_path / "a.csv"
    anchors.write_text("x,y,value\n85,50,325\n")
    labels = tmp_path / "review.html"
    assert (
        main(["review", str(src), "--output", str(labels), "--anchors", str(anchors)])
        == 0
    )
    text = labels.read_text(encoding="utf8")
    assert '"mode": "labels"' in text and '"coordinate_width": 160' in text
    assert '"value": 325.0' in text and "data:image/png;base64," in text
    assert "fetch(" not in text
    gcps = tmp_path / "gcp.html"
    assert (
        main(
            [
                "review",
                str(src),
                "--output",
                str(gcps),
                "--mode",
                "gcps",
                "--max-dimension",
                "80",
            ]
        )
        == 0
    )
    text = gcps.read_text(encoding="utf8")
    assert (
        '"mode": "gcps"' in text
        and '"coordinate_width": 160' in text
        and '"image_width": 80' in text
    )


def test_shapefile_cannot_replace_source_sidecar(tmp_path):
    src = tmp_path / "map.tif"
    _image(src)
    projection = tmp_path / "map.prj"
    projection.write_text("source metadata")
    assert (
        main(
            [
                "digitize",
                str(src),
                "--output",
                str(tmp_path / "map.shp"),
                "--no-ocr",
                "--overwrite",
            ]
        )
        == 1
    )
    assert projection.read_text() == "source metadata"


def test_manifest_selects_only_named_rasters(tmp_path):
    src = tmp_path / "maps"
    src.mkdir()
    _image(src / "one.tif")
    _image(src / "overview.tif")
    manifest = tmp_path / "selected.json"
    manifest.write_text('["one.tif"]')
    out = tmp_path / "selected"
    assert (
        main(
            [
                "digitize",
                str(src),
                "--manifest",
                str(manifest),
                "--output",
                str(out),
                "--no-ocr",
                "--format",
                "gpkg",
            ]
        )
        == 0
    )
    assert (out / "one.tif.gpkg").exists() and not (out / "overview.tif.gpkg").exists()


def test_manifest_can_calibrate_per_sheet_not_global(tmp_path, monkeypatch):
    from gravdigitizer import labels
    from gravdigitizer.labels import LabelAnchor

    src = tmp_path / "maps"
    src.mkdir()
    _image(src / "one.tif")
    _image(src / "two.tif")
    signs = []

    def detect(*a, **kwargs):
        signs.append(kwargs["unsigned_sign"])
        return [LabelAnchor(85, 50, -32.5, 0.95, "ocr")]

    monkeypatch.setattr(labels, "detect_label_anchors", detect)
    manifest = tmp_path / "selected.json"
    manifest.write_text(
        '[{"file":"one.tif","unsigned_sign":-1,"label_range":[-50,-20],"label_step":0.5,"implicit_decimal_places":1},"two.tif"]'
    )
    out = tmp_path / "out"
    assert (
        main(
            [
                "digitize",
                str(src),
                "--manifest",
                str(manifest),
                "--output",
                str(out),
                "--keep-grid",
                "--no-auto-frame",
            ]
        )
        == 0
    )
    assert signs == [-1, None]
    report = json.loads((out / "report.json").read_text())
    assert report["maps"][0]["label_detection"] == "ocr_calibrated"
    assert report["maps"][1]["label_detection"] == "ocr_candidates_only"


def test_merge_and_clip_polygon_cli(tmp_path):
    from shapely.geometry import LineString

    a = tmp_path / "a.gpkg"
    b = tmp_path / "b.gpkg"
    pred = gpd.GeoDataFrame(
        {"Z_mGal": [-38.5], "Source": ["a"]},
        geometry=[LineString([(500000, 7000000), (500100, 7000000)])],
        crs="EPSG:32650",
    )
    pred.to_file(a, driver="GPKG")
    pred.to_file(b, driver="GPKG")
    manifest = tmp_path / "merge.json"
    manifest.write_text('[{"path":"a.gpkg","sheet":"A"},{"path":"b.gpkg","sheet":"B"}]')
    output = tmp_path / "merged.shp"
    assert (
        main(
            [
                "merge",
                "--manifest",
                str(manifest),
                "--output",
                str(output),
                "--crs",
                "EPSG:32650",
            ]
        )
        == 0
    )
    assert len(gpd.read_file(output)) == 1
    assert (tmp_path / "merged.provenance.json").exists()
    reference = tmp_path / "reference.gpkg"
    pred["Z_mGal"] = 385.0
    pred.to_file(reference, driver="GPKG")
    polygon = tmp_path / "frame.json"
    polygon.write_text(
        "[[499990,6999990],[500110,6999990],[500110,7000010],[499990,7000010]]"
    )
    metrics = tmp_path / "metrics.json"
    assert (
        main(
            [
                "evaluate",
                str(output),
                str(reference),
                "--output",
                str(metrics),
                "--clip-polygon",
                str(polygon),
                "--clip-crs",
                "EPSG:32650",
                "--reference-value-scale",
                "-0.1",
            ]
        )
        == 0
    )
    report = json.loads(metrics.read_text())
    assert report["recall"] == 1.0 and report["label_accuracy_matched"] == 1.0


def test_unsigned_ocr_is_review_candidate_only_even_with_calibration(
    tmp_path, monkeypatch
):
    import csv

    import pytest

    from gravdigitizer import labels
    from gravdigitizer.labels import LabelAnchor, load_label_anchors

    src = tmp_path / "map.tif"
    _image(src)
    observed = []

    def detect(*args, **kwargs):
        observed.append(kwargs)
        return [LabelAnchor(85, 50, 38.5, 0.95, "ocr_unsigned", "385")]

    monkeypatch.setattr(labels, "detect_label_anchors", detect)
    output = tmp_path / "lines.shp"
    flags = [
        "--no-auto-frame",
        "--keep-grid",
        "--export-anchors",
        "--label-range",
        "-50",
        "-20",
        "--label-step",
        ".5",
        "--implicit-decimal-places",
        "1",
    ]
    assert main(["digitize", str(src), "--output", str(output), *flags]) == 0
    report = _summary(output)
    assert (
        observed[0]["include_unsigned_review"] is True
        and observed[0]["unsigned_sign"] is None
    )
    assert report["unsigned_anchor_count"] == 1 and report["labeled_count"] == 0
    assert gpd.read_file(output).Z_mGal.isna().all()
    anchors = output.with_suffix(".anchors.csv")
    with anchors.open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert (
        row["source"] == "ocr_unsigned"
        and row["text"] == "385"
        and row["value"] == "38.5"
    )
    with pytest.raises(ValueError, match="provisional unsigned"):
        load_label_anchors(anchors)
    html = tmp_path / "review.html"
    assert (
        main(["review", str(src), "--output", str(html), "--anchors", str(anchors)])
        == 0
    )
    content = html.read_text(encoding="utf8")
    assert '"source": "ocr_unsigned"' in content and '"text": "385"' in content
    assert (
        "checked.disabled=!signReady(a)" in content
        and "a.approved&&signReady(a)" in content
    )
    corrected = tmp_path / "manual.csv"
    corrected.write_text("x,y,value,confidence\n85,50,-38.5,1\n")
    assert load_label_anchors(corrected)[0].value == -38.5
    manual = tmp_path / "manual.shp"
    assert (
        main(
            [
                "digitize",
                str(src),
                "--output",
                str(manual),
                "--labels",
                str(corrected),
                "--no-auto-frame",
                "--keep-grid",
            ]
        )
        == 0
    )
    assert -38.5 in gpd.read_file(manual).Z_mGal.tolist()


def test_review_sign_gate_javascript_if_node_available():
    import shutil
    import subprocess

    import pytest

    from gravdigitizer.review import _PAGE

    node = shutil.which("node")
    if node is None:
        pytest.skip(
            "Node not installed; HTML generation and inference policy covered separately"
        )
    source = "\n".join(
        line
        for line in _PAGE.splitlines()
        if line.startswith(
            ("function needsSign(", "function signReady(", "function chooseSign(")
        )
    )
    js = (
        """const assert=require('node:assert/strict');const labelMode=true;
    """
        + source
        + """\nlet row={source:'ocr_unsigned',magnitude:38.5,value:38.5,signConfirmed:false,signChoice:'',approved:false};
    assert.equal(signReady(row),false);chooseSign(row,'-1');assert.equal(signReady(row),true);assert.equal(row.value,-38.5);assert.equal(row.approved,false);
    row.approved=true;chooseSign(row,'');assert.equal(signReady(row),false);assert.equal(row.approved,false);
    chooseSign(row,'1');assert.equal(row.value,38.5);assert.equal(signReady(row),true);
    let rapid={source:'rapid_ocr_unsigned',magnitude:38.5,value:38.5,signConfirmed:false,signChoice:'',approved:false};
    assert.equal(signReady(rapid),false);chooseSign(rapid,'-1');assert.equal(signReady(rapid),true);assert.equal(rapid.value,-38.5);"""
    )
    subprocess.run([node, "-e", js], check=True, capture_output=True, text=True)


def test_manifest_gcp_inline_and_relative_controls(tmp_path):
    src = tmp_path / "maps"
    src.mkdir()
    _image(src / "one.tif", False)
    _image(src / "two.tif", False)
    controls = tmp_path / "controls"
    controls.mkdir()
    points = [
        [0, 0, 500005, 6999995],
        [100, 0, 501005, 6999995],
        [0, 100, 500005, 6998995],
    ]
    (controls / "two.csv").write_text(
        "col,row,x,y\n0,0,500005,6999995\n100,0,501005,6999995\n0,100,500005,6998995\n"
    )
    manifest = controls / "selected.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "file": "one.tif",
                    "crs": "EPSG:32650",
                    "gcps": points,
                    "roi": [0, 0, 160, 140],
                    "max_dimension": 0,
                },
                {
                    "file": "two.tif",
                    "crs": "EPSG:32650",
                    "gcps": "two.csv",
                    "roi": [0, 0, 80, 70],
                    "max_dimension": 80,
                },
            ]
        )
    )
    out = tmp_path / "out"
    assert (
        main(
            [
                "digitize",
                str(src),
                "--manifest",
                str(manifest),
                "--output",
                str(out),
                "--no-ocr",
                "--format",
                "gpkg",
                "--no-auto-frame",
                "--keep-grid",
                "--min-length",
                "15",
            ]
        )
        == 0
    )
    report = json.loads((out / "report.json").read_text())
    first, second = report["maps"]
    assert first["gcp_input_count"] == 3 and first["gcp_input_source"] == "inline"
    assert (
        second["gcp_input_count"] == 3
        and Path(second["gcp_input_source"]) == controls / "two.csv"
    )
    assert (
        first["width"] == 160
        and second["width"] == 80
        and second["requested_roi"] == [0, 0, 80, 70]
    )
    for name in ("one.tif.gpkg", "two.tif.gpkg"):
        frame = gpd.read_file(out / name)
        assert frame.crs.to_epsg() == 32650 and len(frame) > 0
        assert 500000 < frame.total_bounds[0] < 501600


def test_manifest_invalid_controls_rejected_before_outputs(tmp_path):
    src = tmp_path / "maps"
    src.mkdir()
    _image(src / "one.tif", False)
    manifest = tmp_path / "m.json"
    out = tmp_path / "out"
    points = [
        [0, 0, 500005, 6999995],
        [100, 0, 501005, 6999995],
        [0, 100, 500005, 6998995],
    ]
    invalid = [
        {"gcps": points},
        {"crs": "not a CRS", "gcps": points},
        {"crs": "EPSG:32650", "gcps": [[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2]]},
        {"roi": [0, 0, False, 20]},
        {"max_dimension": True},
    ]
    for overrides in invalid:
        manifest.write_text(json.dumps([{"file": "one.tif", **overrides}]))
        assert (
            main(
                [
                    "digitize",
                    str(src),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out),
                    "--no-ocr",
                ]
            )
            == 2
        )
        assert not out.exists()


def test_manifest_gcp_file_cannot_be_overwritten_by_report(tmp_path):
    src = tmp_path / "maps"
    src.mkdir()
    _image(src / "one.tif", False)
    controls = tmp_path / "controls.json"
    original = "[[0,0,500005,6999995],[100,0,501005,6999995],[0,100,500005,6998995]]"
    controls.write_text(original)
    manifest = tmp_path / "m.json"
    manifest.write_text(
        '[{"file":"one.tif","crs":"EPSG:32650","gcps":"controls.json"}]'
    )
    assert (
        main(
            [
                "digitize",
                str(src),
                "--manifest",
                str(manifest),
                "--output",
                str(tmp_path / "out"),
                "--report",
                str(controls),
                "--overwrite",
                "--no-ocr",
            ]
        )
        == 2
    )
    assert controls.read_text() == original


def test_lower_review_confidence_never_assigns_low_confidence_ocr(
    tmp_path, monkeypatch
):
    from gravdigitizer import labels
    from gravdigitizer.labels import LabelAnchor

    src = tmp_path / "map.tif"
    _image(src)
    observed = []

    def detect(*args, **kwargs):
        observed.append(kwargs)
        # Even if the detector ever returns a low-confidence signed candidate,
        # the pipeline's independent acceptance threshold still filters it.
        return [
            LabelAnchor(85, 50, 38.5, 0.65, "ocr_unsigned", "385"),
            LabelAnchor(85, 50, -40, 0.65, "ocr", "-40"),
            LabelAnchor(85, 50, -38.5, 0.95, "ocr", "-385"),
        ]

    monkeypatch.setattr(labels, "detect_label_anchors", detect)
    out = tmp_path / "lines.shp"
    flags = [
        "--no-auto-frame",
        "--keep-grid",
        "--export-anchors",
        "--label-range",
        "-50",
        "-20",
        "--label-step",
        "0.5",
        "--ocr-confidence",
        "0.8",
        "--review-confidence",
        "0.6",
    ]
    assert main(["digitize", str(src), "--output", str(out), *flags]) == 0
    report = _summary(out)
    assert (
        observed[0]["review_min_confidence"] == 0.6
        and observed[0]["min_confidence"] == 0.8
    )
    assert report["label_convention"]["effective_review_confidence"] == 0.6
    assert report["anchor_count"] == 3 and report["unsigned_anchor_count"] == 1
    values = set(gpd.read_file(out).Z_mGal.dropna().tolist())
    # Any assignment must be the high-confidence signed value, never either low candidate.
    assert values == {-38.5}


def test_manifest_review_confidence_is_per_sheet(tmp_path, monkeypatch):
    from gravdigitizer import labels
    from gravdigitizer.labels import LabelAnchor

    src = tmp_path / "maps"
    src.mkdir()
    _image(src / "one.tif")
    _image(src / "two.tif")
    seen = []

    def detect(*args, **kwargs):
        seen.append(kwargs["review_min_confidence"])
        return [LabelAnchor(85, 50, 38.5, 0.9, "ocr_unsigned", "385")]

    monkeypatch.setattr(labels, "detect_label_anchors", detect)
    manifest = tmp_path / "m.json"
    manifest.write_text('[{"file":"one.tif","review_confidence":0.6},"two.tif"]')
    out = tmp_path / "out"
    assert (
        main(
            [
                "digitize",
                str(src),
                "--manifest",
                str(manifest),
                "--output",
                str(out),
                "--keep-grid",
                "--no-auto-frame",
            ]
        )
        == 0
    )
    assert seen == [0.6, None]
    report = json.loads((out / "report.json").read_text())
    assert report["maps"][0]["label_convention"]["effective_review_confidence"] == 0.6
    assert report["maps"][1]["label_convention"]["effective_review_confidence"] == 0.8
    manifest.write_text('[{"file":"one.tif","review_confidence":1.1}]')
    assert (
        main(
            [
                "digitize",
                str(src),
                "--manifest",
                str(manifest),
                "--output",
                str(tmp_path / "invalid"),
            ]
        )
        == 2
    )


def test_qc_cli_is_read_only_and_reports_flags(tmp_path):
    from shapely.geometry import LineString

    vector = tmp_path / "lines.gpkg"
    frame = gpd.GeoDataFrame(
        {
            "Id": [1, 1],
            "Z_mGal": [-38.5, None],
            "Conf": [0.9, 0.2],
            "Sheet": ["A", "A"],
        },
        geometry=[
            LineString([(500000, 7000000), (500100, 7000000)]),
            LineString([(500020, 7000010), (500030, 7000010)]),
        ],
        crs="EPSG:32650",
    )
    frame.to_file(vector, driver="GPKG")
    original = vector.read_bytes()
    result = tmp_path / "audit.json"
    assert (
        main(
            [
                "qc",
                str(vector),
                "--output",
                str(result),
                "--near-distance-m",
                "0",
                "--expect-sheet",
                "A",
                "--expect-sheet",
                "B",
            ]
        )
        == 0
    )
    report = json.loads(result.read_text())
    assert report["feature_count"] == 2 and report["metric_projected"] is True
    assert report["missing_expected_sheets"] == ["B"]
    assert report["flag_counts"] and vector.read_bytes() == original
    assert (
        main(
            ["qc", str(vector), "--output", str(vector.with_suffix(".provenance.json"))]
        )
        == 2
    )


def test_rapid_engine_is_provisional_even_with_calibration(tmp_path, monkeypatch):
    import csv

    import pytest

    from gravdigitizer import labels, rapid_ocr
    from gravdigitizer.labels import LabelAnchor, load_label_anchors

    src = tmp_path / "map.tif"
    _image(src)
    observed = []

    def detect(*args, **kwargs):
        observed.append(kwargs)
        return [
            LabelAnchor(85, 50, -38.5, 0.95, "rapid_ocr_review", "-385"),
            LabelAnchor(42, 70, 42.5, 0.92, "rapid_ocr_unsigned", "425"),
        ]

    monkeypatch.setattr(rapid_ocr, "detect_rapid_review_anchors", detect)

    def forbid(*args, **kwargs):
        raise AssertionError("Tesseract should not run in Rapid mode")

    monkeypatch.setattr(labels, "detect_label_anchors", forbid)
    output = tmp_path / "rapid.shp"
    flags = [
        "--no-auto-frame",
        "--keep-grid",
        "--export-anchors",
        "--ocr-engine",
        "rapid",
        "--label-range",
        "-50",
        "-20",
        "--label-step",
        "0.5",
        "--implicit-decimal-places",
        "1",
    ]
    assert main(["digitize", str(src), "--output", str(output), *flags]) == 0
    report = _summary(output)
    assert (
        report["label_detection"] == "rapid_review_only"
        and report["label_detection_engine"] == "rapid"
    )
    assert (
        report["rapid_review_count"] == 2
        and report["unsigned_anchor_count"] == 1
        and report["labeled_count"] == 0
    )
    assert observed[0]["value_range"] == (-50, -20)
    assert gpd.read_file(output).Z_mGal.isna().all()
    anchors = output.with_suffix(".anchors.csv")
    with anchors.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert {row["source"] for row in rows} == {"rapid_ocr_review", "rapid_ocr_unsigned"}
    assert {row["text"] for row in rows} == {"-385", "425"}
    with pytest.raises(ValueError, match="provisional"):
        load_label_anchors(anchors)
    html = tmp_path / "rapid.html"
    assert (
        main(["review", str(src), "--output", str(html), "--anchors", str(anchors)])
        == 0
    )
    content = html.read_text(encoding="utf8")
    assert (
        '"source": "rapid_ocr_review"' in content
        and '"source": "rapid_ocr_unsigned"' in content
    )


def test_manifest_can_choose_rapid_for_only_one_sheet(tmp_path, monkeypatch):
    from gravdigitizer import labels, rapid_ocr

    seen = []

    def rapid(*args, **kwargs):
        seen.append("rapid")
        return []

    def tesseract(*args, **kwargs):
        seen.append("tesseract")
        return []

    monkeypatch.setattr(rapid_ocr, "detect_rapid_review_anchors", rapid)
    monkeypatch.setattr(labels, "detect_label_anchors", tesseract)
    src = tmp_path / "maps"
    src.mkdir()
    _image(src / "one.tif")
    _image(src / "two.tif")
    manifest = tmp_path / "m.json"
    manifest.write_text('[{"file":"one.tif","ocr_engine":"rapid"},"two.tif"]')
    out = tmp_path / "out"
    assert (
        main(
            [
                "digitize",
                str(src),
                "--manifest",
                str(manifest),
                "--output",
                str(out),
                "--keep-grid",
                "--no-auto-frame",
            ]
        )
        == 0
    )
    assert seen == ["rapid", "tesseract"]
    report = json.loads((out / "report.json").read_text())
    assert report["maps"][0]["label_detection_engine"] == "rapid"
    assert report["maps"][1]["label_detection_engine"] == "tesseract"
    manifest.write_text('[{"file":"one.tif","ocr_engine":"remote"}]')
    assert (
        main(
            [
                "digitize",
                str(src),
                "--manifest",
                str(manifest),
                "--output",
                str(tmp_path / "invalid"),
            ]
        )
        == 2
    )


def test_clip_frame_cli_preserves_input_and_reports_mapping(tmp_path):
    from shapely.geometry import LineString

    source = tmp_path / "sheet.gpkg"
    gpd.GeoDataFrame(
        {"Id": [1, 2, 3], "Z_mGal": [-38.5, None, -40.0]},
        geometry=[
            LineString([(-4, 4), (14, 4)]),
            LineString([(2, 6), (8, 6)]),
            LineString([(-5, 15), (15, 15)]),
        ],
        crs="EPSG:32650",
    ).to_file(source, driver="GPKG", index=False)
    original = source.read_bytes()
    polygon = tmp_path / "frame.json"
    polygon.write_text(json.dumps([[0, 0], [10, 0], [10, 10], [0, 10]]))
    output = tmp_path / "clip.gpkg"
    report = tmp_path / "mapping.json"
    args = [
        "clip",
        str(source),
        "--polygon",
        str(polygon),
        "--polygon-crs",
        "EPSG:32650",
        "--output",
        str(output),
        "--report",
        str(report),
    ]
    assert main(args) == 0
    assert source.read_bytes() == original
    assert report.is_file()
    clipped = gpd.read_file(output)
    assert len(clipped) == 2
    assert clipped.crs.to_epsg() == 32650
    assert clipped.geometry.length.sum() == 16
    assert clipped.Z_mGal.isna().sum() == 1
    assert -38.5 in clipped.Z_mGal.tolist()
    assert {"ParentId", "Part"} <= set(clipped.columns)
    assert main(args) == 2  # no overwrite of existing generated output/report
    assert source.read_bytes() == original
    protected = [
        "clip",
        str(source),
        "--polygon",
        str(polygon),
        "--polygon-crs",
        "EPSG:32650",
        "--output",
        str(tmp_path / "other.gpkg"),
        "--report",
        str(polygon),
    ]
    assert main(protected) == 2
    assert not (tmp_path / "other.gpkg").exists()
    assert source.read_bytes() == original
    same = [
        "clip",
        str(source),
        "--polygon",
        str(polygon),
        "--polygon-crs",
        "EPSG:32650",
        "--output",
        str(source),
    ]
    assert main(same) == 2
    assert source.read_bytes() == original
