"""Synthetic end-to-end CLI checks; no private data fixtures."""

import hashlib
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
    report = json.loads(out.with_suffix(".report.json").read_text())["maps"][0]
    assert report["gcp_input_sha256"] == hashlib.sha256(gcps.read_bytes()).hexdigest()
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
    pred["dg"] = 385.0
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
                "--reference-value-field",
                "dg",
                "--reference-value-scale",
                "-0.1",
            ]
        )
        == 0
    )
    report = json.loads(metrics.read_text())
    assert report["recall"] == 1.0 and report["label_accuracy_matched"] == 1.0
    assert report["reference_value_field"] == "dg"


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
    assert first["gcp_input_sha256"] is None
    assert (
        second["gcp_input_sha256"]
        == hashlib.sha256((controls / "two.csv").read_bytes()).hexdigest()
    )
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


def test_gravity_review_partitions_candidates_and_preserves_nulls(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from gravdigitizer import contours, semantic
    from gravdigitizer.contours import PixelContour

    src = tmp_path / "map.tif"
    _image(src)
    lines = [
        PixelContour(np.array([[20, 50], [40, 55], [80, 60]]), 60.0, 0.9, False),
        PixelContour(np.array([[10, 90], [40, 95], [80, 99]]), 70.0, 0.8, False),
        PixelContour(np.array([[15, 20], [40, 25], [85, 30]]), 70.0, 0.5, False),
    ]
    monkeypatch.setattr(contours, "extract_contours", lambda *args, **kwargs: lines)
    monkeypatch.setattr(
        semantic,
        "classify_contours",
        lambda *args, **kwargs: [
            SimpleNamespace(
                class_name="gravity_candidate", confidence=0.9, reason=("supported",)
            ),
            SimpleNamespace(class_name="other_line", confidence=0.8, reason=("other",)),
            SimpleNamespace(
                class_name="gravity_candidate",
                confidence=0.8,
                reason=("low tracing confidence",),
            ),
        ],
    )
    output = tmp_path / "selected.shp"
    assert (
        main(
            [
                "digitize",
                str(src),
                "--output",
                str(output),
                "--gravity-review",
                "--min-contour-confidence",
                ".7",
                "--no-ocr",
                "--preview",
            ]
        )
        == 0
    )
    report = _summary(output)
    review = output.with_suffix(".review.shp")
    assert report["contour_count"] == 1 and report["review_contour_count"] == 2
    assert report["gravity_review"] and report["text_removal_requested"] is False
    assert [(x["layer"], x["Id"]) for x in report["semantic_classifications"]] == [
        ("main", 1),
        ("review", 1),
        ("review", 2),
    ]
    assert len(gpd.read_file(output)) == 1 and len(gpd.read_file(review)) == 2
    assert gpd.read_file(review).Z_mGal.isna().all()
    assert report["hachure_inferred_count"] == 0
    assert output.with_suffix(".preview.png").is_file()
    assert (
        report["semantic_classifications"][0]["final_label_assignment"]["value"] is None
    )
    assert (
        main(["digitize", str(src), "--output", str(output), "--no-ocr", "--overwrite"])
        == 1
    )
    assert (
        len(gpd.read_file(review)) == 2
    )  # stale review layer cannot masquerade as baseline


def test_gravity_review_options_require_explicit_mode_and_step(tmp_path):
    src = tmp_path / "map.tif"
    _image(src)
    base = ["digitize", str(src), "--output", str(tmp_path / "out.shp")]
    assert main([*base, "--remove-label-text"]) == 2
    assert main([*base, "--gravity-review", "--gravity-threshold", "2"]) == 2
    assert main([*base, "--gravity-review", "--hachure-convention", "decrease"]) == 2
    assert main([*base, "--label-step", ".5", "--hachure-convention", "decrease"]) == 2


def test_gravity_text_mask_and_bridge_actual_tracing(tmp_path, monkeypatch):
    import cv2

    from gravdigitizer import labels
    from gravdigitizer.labels import LabelAnchor

    raw = np.full((220, 320), 255, np.uint8)
    cv2.putText(raw, "385", (118, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    cv2.line(raw, (5, 107), (110, 107), 0, 2)
    cv2.line(raw, (185, 107), (315, 107), 0, 2)
    cv2.ellipse(raw, (160, 167), (70, 30), 0, 0, 360, 0, 2)
    source = tmp_path / "map.tif"
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=320,
        height=220,
        count=1,
        dtype="uint8",
        crs="EPSG:32650",
        transform=from_origin(500000, 7000000, 10, 10),
    ) as dst:
        dst.write(raw, 1)
    monkeypatch.setattr(
        labels,
        "detect_label_anchors",
        lambda *args, **kwargs: [
            LabelAnchor(147, 109, 38.5, 0.99, "ocr_unsigned", "385")
        ],
    )
    output = tmp_path / "out.gpkg"
    assert (
        main(
            [
                "digitize",
                str(source),
                "--output",
                str(output),
                "--gravity-review",
                "--remove-label-text",
                "--no-auto-frame",
                "--keep-grid",
                "--max-gap-px",
                "8",
                "--export-anchors",
                "--label-range",
                "-50",
                "-20",
                "--label-step",
                ".5",
            ]
        )
        == 0
    )
    report = _summary(output)
    assert report["text_mask_removed_pixels"] > 0
    assert len(report["text_regions"]) == 1
    assert any(row["text_bridges"] for row in report["semantic_classifications"])
    assert report["labeled_count"] == 0
    mask = np.array(Image.open(output.with_suffix(".textmask.png")))
    from gravdigitizer.georef import load_raster

    working = load_raster(source).image
    assert np.all(working[mask > 0] < 255)
    assert not mask[:, :115].any() and not mask[:, 183:].any()
    assert len(gpd.read_file(output)) > 0  # curved, solid ellipse is supported
    assert gpd.read_file(output).Z_mGal.isna().all()
    assert gpd.read_file(output.with_suffix(".review.gpkg")).Z_mGal.isna().all()


def test_false_numeric_ocr_of_small_contour_loops_cannot_erase_them(
    tmp_path, monkeypatch
):
    import cv2

    from gravdigitizer import labels
    from gravdigitizer.labels import LabelAnchor

    raw = np.full((220, 320), 255, np.uint8)
    for x in (125, 147, 169):
        cv2.circle(raw, (x, 110), 8, 0, 2)
    source = tmp_path / "map.tif"
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=320,
        height=220,
        count=1,
        dtype="uint8",
        crs="EPSG:32650",
        transform=from_origin(500000, 7000000, 10, 10),
    ) as dst:
        dst.write(raw, 1)
    monkeypatch.setattr(
        labels,
        "detect_label_anchors",
        lambda *args, **kwargs: [
            LabelAnchor(147, 110, 0, 0.99, "rapid_ocr_unsigned", "000")
        ],
    )
    output = tmp_path / "out.gpkg"
    assert (
        main(
            [
                "digitize",
                str(source),
                "--output",
                str(output),
                "--gravity-review",
                "--remove-label-text",
                "--no-auto-frame",
                "--keep-grid",
                "--min-length",
                "15",
                "--max-gap-px",
                "4",
            ]
        )
        == 0
    )
    report = _summary(output)
    assert report["text_mask_removed_pixels"] == 0
    assert report["unmasked_candidate_count"] == 3
    assert report["candidate_count"] == 3
    assert len(gpd.read_file(output.with_suffix(".unmasked.gpkg"))) == 3
    assert (
        len(gpd.read_file(output))
        + len(gpd.read_file(output.with_suffix(".review.gpkg")))
        == 3
    )
    assert not np.array(Image.open(output.with_suffix(".textmask.png"))).any()


def test_signed_ocr_bridge_and_rapid_review_value_on_same_geometry(
    tmp_path, monkeypatch
):
    import cv2

    from gravdigitizer import labels, rapid_ocr
    from gravdigitizer.labels import LabelAnchor

    raw = np.full((420, 640), 255, np.uint8)
    cv2.polylines(
        raw,
        [np.array([(20, 140), (100, 150), (180, 190), (216, 204), (257, 204)])],
        False,
        0,
        3,
    )
    cv2.polylines(
        raw,
        [np.array([(352, 204), (389, 204), (440, 181), (520, 150), (620, 140)])],
        False,
        0,
        3,
    )
    cv2.putText(
        raw, "-385", (267, 214), cv2.FONT_HERSHEY_SIMPLEX, 1.05, 0, 2, cv2.LINE_8
    )
    cv2.polylines(
        raw,
        [np.array([(20, 310), (150, 290), (300, 270), (450, 290), (620, 310)])],
        False,
        0,
        3,
    )
    source = tmp_path / "map.png"
    Image.fromarray(np.where(raw < 128, 0, 255).astype(np.uint8)).save(source)
    monkeypatch.setattr(
        labels,
        "detect_label_anchors",
        lambda *args, **kwargs: [LabelAnchor(304, 203.5, -38.5, 0.90, "ocr", "-385")],
    )
    monkeypatch.setattr(
        rapid_ocr,
        "detect_rapid_review_anchors",
        lambda *args, **kwargs: [
            LabelAnchor(304, 203.5, -38.5, 0.90, "rapid_ocr_review", "-385")
        ],
    )
    flags = [
        "--allow-pixel",
        "--no-auto-frame",
        "--keep-grid",
        "--gravity-review",
        "--remove-label-text",
        "--label-range",
        "-50",
        "50",
        "--label-step",
        ".5",
        "--implicit-decimal-places",
        "1",
    ]
    signed = tmp_path / "signed.gpkg"
    assert main(["digitize", str(source), "--output", str(signed), *flags]) == 0
    report = _summary(signed)
    assert report["labeled_count"] == 1 and report["text_mask_removed_pixels"] > 0
    frame = gpd.read_file(signed)
    assert -38.5 in frame.Z_mGal.tolist() and frame.Z_mGal.isna().sum() == 1
    assert any(
        row["direct_label_evidence"]["reason"] == "confirmed restored text gap"
        for row in report["semantic_classifications"]
    )
    rapid = tmp_path / "rapid.gpkg"
    assert (
        main(
            [
                "digitize",
                str(source),
                "--output",
                str(rapid),
                "--ocr-engine",
                "rapid",
                *flags,
            ]
        )
        == 0
    )
    review = _summary(rapid)
    assert review["labeled_count"] == 0 and review["text_mask_removed_pixels"] > 0
    assert gpd.read_file(rapid).Z_mGal.isna().all()
    assert review["provisional_bridge_label_count"] == 1
    assert any(
        row["provisional_label_evidence"] for row in review["semantic_classifications"]
    )
    import csv

    with rapid.with_suffix(".values_review.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    proposed = [row for row in rows if row["candidate_value"]]
    assert len(proposed) == 1
    assert proposed[0]["candidate_value"] == "-38.5"
    assert proposed[0]["sign_state"] == "ocr_explicit_sign"
    assert proposed[0]["candidate_review_only"] == "True"
    assert proposed[0]["raw_text"] == "-385"
    assert proposed[0]["layer"] == "main"
    assert all(not row["Z_mGal"] for row in rows)
    with signed.with_suffix(".values_review.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        signed_rows = list(csv.DictReader(stream))
    assert (
        sum(
            row["Z_mGal"] == "-38.5" and row["Z_method"] == "ocr" for row in signed_rows
        )
        == 1
    )
    assert not any(row["candidate_value"] for row in signed_rows)

    from gravdigitizer import gap_ocr
    from gravdigitizer.gap_ocr import GapOCRProposal, GapOCRResult

    def proposals(image, candidates, **kwargs):
        # Distinct unmasked path geometry is available, but new proposals
        # must not influence the already finalized masked trace.
        assert len(candidates) >= 2
        old = kwargs["existing_anchors"]
        assert len(old) == 1
        conflict = LabelAnchor(304, 203.5, -39.5, 0.95, "rapid_ocr_review", "-395")
        added = LabelAnchor(150, 270, 37.5, 0.97, "rapid_ocr_unsigned", "375")

        def proposal(anchor, status):
            return GapOCRProposal(
                (0, 1),
                ((257.0, 204.0), (352.0, 204.0)),
                0.93,
                0.98,
                95.0,
                0.94,
                (2, 3),
                (240, 190, 360, 220),
                ((anchor.text, anchor.confidence, "test"),),
                anchor,
                status,
            )

        return GapOCRResult(
            [*old, added],
            [
                proposal(conflict, "conflicting_existing_anchor"),
                proposal(added, "added_review_candidate"),
                GapOCRProposal(
                    (0, 1),
                    ((257.0, 204.0), (352.0, 204.0)),
                    0.93,
                    0.98,
                    95.0,
                    0.94,
                    (2, 3),
                    (240, 190, 360, 220),
                    (("+390", 0.98, "test"), ("385", 0.95, "test")),
                    None,
                    "conflicting_magnitudes",
                ),
            ],
            {"new_anchors": 1, "conflicts": 2},
        )

    monkeypatch.setattr(gap_ocr, "propose_gap_review_anchors", proposals)
    gap = tmp_path / "gap.gpkg"
    assert (
        main(
            [
                "digitize",
                str(source),
                "--output",
                str(gap),
                "--ocr-engine",
                "rapid",
                "--gap-ocr-review",
                *flags,
            ]
        )
        == 0
    )
    gap_report = _summary(gap)
    assert gap_report["gap_ocr_review"]["conflicting_bridge_values_abstained"] == 1
    assert gap_report["anchor_count"] == review["anchor_count"]
    for suffix in (".gpkg", ".review.gpkg", ".unmasked.gpkg"):
        a = gpd.read_file(rapid.with_suffix(suffix))
        b = gpd.read_file(gap.with_suffix(suffix))
        assert a.geometry.equals(b.geometry) and a.Z_mGal.equals(b.Z_mGal)
    assert (
        rapid.with_suffix(".textmask.png").read_bytes()
        == gap.with_suffix(".textmask.png").read_bytes()
    )
    assert any(
        row["provisional_label_evidence"]
        and row["provisional_label_evidence"]["sign_state"] == "conflict"
        and row["provisional_label_evidence"]["value"] is None
        for row in gap_report["semantic_classifications"]
    )
    gap_csv = gap.with_suffix(".gap_ocr_review.csv")
    with gap_csv.open(encoding="utf-8-sig", newline="") as stream:
        gap_rows = list(csv.DictReader(stream))
    assert len(gap_rows) == 3 and all(
        r["review_only"] == "True" and not r["candidate_value"] for r in gap_rows
    )
    assert (
        gap_rows[0]["sign_state"] == "conflict" and gap_rows[1]["magnitude"] == "37.5"
    )
    assert all(r["unmasked_Id_a"] and r["unmasked_Id_b"] for r in gap_rows)
    from gravdigitizer.apply_values import layer_fingerprint

    assert all(
        r["unmasked_fingerprint"]
        == layer_fingerprint(gap.with_suffix(".unmasked.gpkg"))
        and r["coordinate_space"] == "working_pixel_centers_x_col_y_row"
        for r in gap_rows
    )
    assert gap_rows[2]["sign_state"] == "conflict"
    assert any(
        len(row["provisional_label_evidence"].get("gap_ocr_conflicts", [])) == 2
        for row in gap_report["semantic_classifications"]
        if row["provisional_label_evidence"]
    )
    assert (
        main(
            [
                "apply-values",
                str(gap),
                "--review",
                str(gap_csv),
                "--output",
                str(tmp_path / "bad_apply.gpkg"),
            ]
        )
        == 2
    )
    assert (
        main(
            [
                "digitize",
                str(source),
                "--output",
                str(tmp_path / "bad.gpkg"),
                "--gap-ocr-review",
                "--ocr-engine",
                "rapid",
                "--allow-pixel",
            ]
        )
        == 2
    )


def test_provisional_hachure_suggestion_csv_remains_null_z(tmp_path, monkeypatch):
    import csv
    from types import SimpleNamespace

    from gravdigitizer import contours, hachures, semantic, textmask
    from gravdigitizer.contours import PixelContour
    from gravdigitizer.hachures import HachureEvidence

    theta = np.linspace(0, 2 * np.pi, 181)
    lines = [
        PixelContour(
            np.round(np.c_[np.cos(theta) * r, np.sin(theta) * r] + [80, 70]),
            2 * np.pi * r,
            0.95,
            True,
        )
        for r in (55, 20)
    ]
    monkeypatch.setattr(contours, "extract_contours", lambda *args, **kwargs: lines)
    monkeypatch.setattr(
        semantic,
        "classify_contours",
        lambda *args, **kwargs: [
            SimpleNamespace(
                class_name="gravity_candidate", confidence=0.95, reason=("test",)
            )
            for _ in lines
        ],
    )
    monkeypatch.setattr(
        hachures,
        "detect_hachures",
        lambda *args, **kwargs: {
            i: HachureEvidence("inward", 0.95, (), "test") for i in range(2)
        },
    )
    reading = {
        "value": -38.5,
        "magnitude": 38.5,
        "confidence": 0.95,
        "source": "rapid_ocr_review",
        "sign_state": "ocr_explicit_sign",
        "text": "-385",
        "region_index": 0,
        "review_only": True,
    }
    monkeypatch.setattr(
        textmask,
        "provisional_bridge_labels",
        lambda *args, **kwargs: [{**reading, "readings": [reading]}, None],
    )
    source = tmp_path / "map.tif"
    _image(source)
    output = tmp_path / "review.gpkg"
    assert (
        main(
            [
                "digitize",
                str(source),
                "--output",
                str(output),
                "--gravity-review",
                "--no-ocr",
                "--label-step",
                ".5",
                "--hachure-convention",
                "decrease",
                "--hachure-tick-px",
                "5",
                "20",
                "--hachure-corridor-px",
                "3",
            ]
        )
        == 0
    )
    report = _summary(output)
    assert (
        report["hachure_review_suggestion_count"] == 1
        and report["hachure_inferred_count"] == 0
    )
    assert report["hachure_detection_parameters"]["min_tick_px"] == 5
    assert gpd.read_file(output).Z_mGal.isna().all()
    with output.with_suffix(".values_review.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    suggestion = next(
        row for row in rows if row["candidate_source"] == "hachure_review_suggestion"
    )
    assert suggestion["candidate_value"] == "-39.0"
    assert suggestion["candidate_review_only"] == "True" and not suggestion["Z_mGal"]
    assert suggestion["hachure_parent_index"] == "0"
    from gravdigitizer import gap_ocr, rapid_ocr
    from gravdigitizer.gap_ocr import GapOCRProposal, GapOCRResult
    from gravdigitizer.labels import LabelAnchor

    monkeypatch.setattr(
        rapid_ocr, "detect_rapid_review_anchors", lambda *args, **kwargs: []
    )
    unresolved = LabelAnchor(100, 70, -37.5, 0.95, "rapid_ocr_review", "-375")
    proposed = GapOCRProposal(
        (0, 1),
        ((98.0, 65.0), (102.0, 75.0)),
        0.93,
        0.98,
        10.0,
        0.94,
        (2, 3),
        (90, 60, 110, 80),
        (("-375", 0.95, "test"),),
        unresolved,
        "added_review_candidate",
    )
    monkeypatch.setattr(
        gap_ocr,
        "propose_gap_review_anchors",
        lambda *args, **kwargs: GapOCRResult(
            [unresolved], [proposed], {"new_anchors": 1}
        ),
    )
    blocked = tmp_path / "blocked.gpkg"
    assert (
        main(
            [
                "digitize",
                str(source),
                "--output",
                str(blocked),
                "--gravity-review",
                "--remove-label-text",
                "--ocr-engine",
                "rapid",
                "--gap-ocr-review",
                "--label-step",
                ".5",
                "--hachure-convention",
                "decrease",
            ]
        )
        == 0
    )
    blocked_report = _summary(blocked)
    assert blocked_report["hachure_review_suggestion_count"] == 0
    assert blocked_report["gap_ocr_review"]["hachure_blocked_nearby_gap_count"] >= 1
    assert gpd.read_file(blocked).Z_mGal.isna().all()
    with blocked.with_suffix(".gap_ocr_review.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        row = next(csv.DictReader(stream))
    assert (
        row["raw_text"] == "-375"
        and row["magnitude"] == "37.5"
        and not row["candidate_value"]
    )
    assert row["calibration_state"] == "unverified_physical_calibration"


def test_rejected_descendant_direct_evidence_blocks_hachure_assignment(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from gravdigitizer import contours, hachures, semantic, textmask
    from gravdigitizer.contours import PixelContour
    from gravdigitizer.hachures import HachureEvidence
    from gravdigitizer.labels import LabelAssignment

    theta = np.linspace(0, 2 * np.pi, 181)
    lines = [
        PixelContour(
            np.round(np.c_[np.cos(theta) * r, np.sin(theta) * r] + [80, 70]),
            2 * np.pi * r,
            0.95,
            True,
        )
        for r in (55, 35, 15)
    ]
    monkeypatch.setattr(contours, "extract_contours", lambda *args, **kwargs: lines)
    monkeypatch.setattr(
        semantic,
        "classify_contours",
        lambda *args, **kwargs: [
            SimpleNamespace(class_name=class_name, confidence=0.9, reason=("test",))
            for class_name in ("gravity_candidate", "gravity_candidate", "ambiguous")
        ],
    )
    monkeypatch.setattr(
        hachures,
        "detect_hachures",
        lambda *args, **kwargs: {
            i: HachureEvidence("inward", 0.95, (), "test") for i in range(3)
        },
    )
    monkeypatch.setattr(
        textmask,
        "assign_label_regions",
        lambda *args, **kwargs: [
            LabelAssignment(-38.5, 1.0, "manual", "anchor"),
            LabelAssignment(None, 0, "unassigned", "no confirmed label bridge"),
            LabelAssignment(-35.0, 1.0, "manual", "conflicting reviewed descendant"),
        ],
    )
    src = tmp_path / "map.tif"
    _image(src)
    out = tmp_path / "out.gpkg"
    assert (
        main(
            [
                "digitize",
                str(src),
                "--output",
                str(out),
                "--gravity-review",
                "--no-ocr",
                "--label-step",
                ".5",
                "--hachure-convention",
                "decrease",
            ]
        )
        == 0
    )
    report = _summary(out)
    assert report["hachure_inferred_count"] == 0
    frame = gpd.read_file(out)
    assert frame.Z_mGal.iloc[0] == -38.5 and np.isnan(frame.Z_mGal.iloc[1])
    assert gpd.read_file(out.with_suffix(".review.gpkg")).Z_mGal.isna().all()


def test_local_hydro_overlay_repartitions_and_preserves_review_binding(
    tmp_path, monkeypatch
):
    import csv
    from types import SimpleNamespace

    from shapely.geometry import LineString

    from gravdigitizer import contours, semantic
    from gravdigitizer.apply_values import layer_fingerprint
    from gravdigitizer.contours import PixelContour

    src = tmp_path / "map.tif"
    _image(src)
    lines = [
        PixelContour(np.array([[20, y], [70, y], [130, y]]), 110, 0.95, False)
        for y in (30, 70, 100)
    ]
    monkeypatch.setattr(contours, "extract_contours", lambda *args, **kwargs: lines)
    monkeypatch.setattr(
        semantic,
        "classify_contours",
        lambda *args, **kwargs: [
            SimpleNamespace(
                class_name="gravity_candidate", confidence=0.95, reason=("test",)
            )
            for _ in lines
        ],
    )
    hydro = tmp_path / "local_hydro.gpkg"

    # First and second candidates parallel matched waterway. Third crosses only.
    def world(x, y):
        return (500000 + (x + 0.5) * 10, 7000000 - (y + 0.5) * 10)

    gpd.GeoDataFrame(
        {"osm_id": [1, 2, 3]},
        geometry=[
            LineString([world(10, 30), world(140, 30)]),
            LineString([world(10, 70), world(140, 70)]),
            LineString([world(80, 90), world(80, 130)]),
        ],
        crs="EPSG:32650",
    ).to_file(hydro, driver="GPKG", layer="waterways", index=False)
    gpd.GeoDataFrame(
        geometry=[LineString([world(10, 5), world(140, 5)])], crs="EPSG:32650"
    ).to_file(hydro, driver="GPKG", layer="water_areas", index=False)
    before = hydro.read_bytes()
    labels = tmp_path / "anchors.csv"
    labels.write_text("x,y,value\n65,70,-38.5\n")
    out = tmp_path / "selected.shp"
    args = [
        "digitize",
        str(src),
        "--output",
        str(out),
        "--gravity-review",
        "--labels",
        str(labels),
        "--hydro-layer",
        str(hydro),
        "--hydro-layer-name",
        "waterways,water_areas",
        "--hydro-georef-verified",
        "--target-crs",
        "EPSG:32651",
        "--hydro-metric-crs",
        "EPSG:32651",
    ]
    assert main(args) == 0
    report = _summary(out)
    details = report["hydrographic_overlay"]
    assert (
        details["status"] == "completed"
        and details["downgraded_count"] == 1
        and details["protected_count"] == 1
    )
    assert [row["layer"] for row in details["metadata"]["layers"]] == [
        "waterways",
        "water_areas",
    ]
    assert details["geometry_crs"] == "EPSG:32650"
    assert details["output_crs"] == "EPSG:32651"
    assert report["contour_count"] == 2 and report["review_contour_count"] == 1
    assert [r["hydro_action"] for r in report["semantic_classifications"]] == [
        "downgraded_to_review",
        "protected",
        "retained",
    ]
    assert [(r["layer"], r["Id"]) for r in report["semantic_classifications"]] == [
        ("review", 1),
        ("main", 1),
        ("main", 2),
    ]
    main_frame = gpd.read_file(out)
    assert main_frame.Z_mGal.iloc[0] == -38.5 and np.isnan(main_frame.Z_mGal.iloc[1])
    review = out.with_suffix(".review.shp")
    assert len(gpd.read_file(review)) == 1 and gpd.read_file(review).Z_mGal.isna().all()
    assert hydro.read_bytes() == before
    with out.with_suffix(".values_review.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["hydro_action"] == "downgraded_to_review" and rows[0][
        "source_fingerprint"
    ] == layer_fingerprint(review)
    assert all(
        r["source_fingerprint"] == layer_fingerprint(out)
        for r in rows
        if r["layer"] == "main"
    )


def test_hydro_abstains_without_verified_georef_and_blocks_source_collision(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from shapely.geometry import LineString

    from gravdigitizer import contours, semantic
    from gravdigitizer.contours import PixelContour

    src = tmp_path / "map.tif"
    _image(src, georef=False)
    monkeypatch.setattr(
        contours,
        "extract_contours",
        lambda *args, **kwargs: [
            PixelContour(np.array([[20, 50], [100, 50]]), 80, 0.9, False)
        ],
    )
    monkeypatch.setattr(
        semantic,
        "classify_contours",
        lambda *args, **kwargs: [
            SimpleNamespace(
                class_name="gravity_candidate", confidence=0.9, reason=("test",)
            )
        ],
    )
    hydro = tmp_path / "water.gpkg"
    gpd.GeoDataFrame(
        geometry=[LineString([(0, 0), (10, 10)])], crs="EPSG:32650"
    ).to_file(hydro, driver="GPKG", index=False)
    old = hydro.read_bytes()
    out = tmp_path / "pixel.gpkg"
    flags = [
        "--gravity-review",
        "--no-ocr",
        "--allow-pixel",
        "--hydro-layer",
        str(hydro),
        "--hydro-georef-verified",
    ]
    assert main(["digitize", str(src), "--output", str(out), *flags]) == 0
    report = _summary(out)
    assert (
        report["hydrographic_overlay"]["status"] == "abstained"
        and report["contour_count"] == 1
    )
    assert (
        main(["digitize", str(src), "--output", str(hydro), *flags, "--overwrite"]) == 1
    )
    assert hydro.read_bytes() == old
    # Georeferenced raster without explicit sheet verification must also abstain.
    geo = tmp_path / "geo.tif"
    _image(geo)
    other = tmp_path / "unverified.gpkg"
    assert (
        main(
            [
                "digitize",
                str(geo),
                "--output",
                str(other),
                "--gravity-review",
                "--no-ocr",
                "--hydro-layer",
                str(hydro),
            ]
        )
        == 0
    )
    assert _summary(other)["hydrographic_overlay"]["status"] == "abstained"
    unsuitable = tmp_path / "bad_metric.gpkg"
    assert (
        main(
            [
                "digitize",
                str(geo),
                "--output",
                str(unsuitable),
                "--gravity-review",
                "--no-ocr",
                "--hydro-layer",
                str(hydro),
                "--hydro-georef-verified",
                "--hydro-metric-crs",
                "EPSG:3857",
            ]
        )
        == 0
    )
    invalid_report = _summary(unsuitable)
    assert (
        invalid_report["hydrographic_overlay"]["status"] == "abstained"
        and invalid_report["contour_count"] == 1
    )
    assert "Web Mercator" in invalid_report["hydrographic_overlay"]["reason"]
    vrt = tmp_path / "remote.vrt"
    vrt.write_text("<OGRVRTDataSource/>")
    assert (
        main(
            [
                "digitize",
                str(geo),
                "--output",
                str(tmp_path / "bad.gpkg"),
                "--gravity-review",
                "--no-ocr",
                "--hydro-layer",
                str(vrt),
                "--hydro-georef-verified",
            ]
        )
        == 2
    )


def test_hydro_manifest_relative_paths_and_per_sheet_verification(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from shapely.geometry import LineString

    from gravdigitizer import contours, semantic
    from gravdigitizer.contours import PixelContour

    maps = tmp_path / "maps"
    maps.mkdir()
    _image(maps / "one.tif")
    _image(maps / "two.tif")
    monkeypatch.setattr(
        contours,
        "extract_contours",
        lambda *args, **kwargs: [
            PixelContour(np.array([[20, 50], [100, 50]]), 80, 0.9, False)
        ],
    )
    monkeypatch.setattr(
        semantic,
        "classify_contours",
        lambda *args, **kwargs: [
            SimpleNamespace(
                class_name="gravity_candidate", confidence=0.9, reason=("test",)
            )
        ],
    )
    control = tmp_path / "control"
    control.mkdir()
    hydro = control / "water.geojson"
    gpd.GeoDataFrame(
        geometry=[LineString([(500205, 6999495), (501005, 6999495)])], crs="EPSG:32650"
    ).to_file(hydro, driver="GeoJSON", index=False)
    manifest = control / "sheets.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "file": "one.tif",
                    "hydro_layer": "water.geojson",
                    "hydro_georef_verified": True,
                },
                {
                    "file": "two.tif",
                    "hydro_layer": "water.geojson",
                    "hydro_georef_verified": False,
                },
            ]
        )
    )
    base = [
        "digitize",
        str(maps),
        "--manifest",
        str(manifest),
        "--gravity-review",
        "--no-ocr",
        "--format",
        "gpkg",
    ]
    out = tmp_path / "out"
    assert main([*base, "--output", str(out)]) == 0
    rows = json.loads((out / "report.json").read_text())["maps"]
    assert [r["hydrographic_overlay"]["status"] for r in rows] == [
        "completed",
        "abstained",
    ]
    assert [r["contour_count"] for r in rows] == [0, 1]
    assert (
        main(
            [
                *base,
                "--output",
                str(tmp_path / "bad"),
                "--hydro-layer",
                str(hydro),
                "--hydro-georef-verified",
            ]
        )
        == 2
    )


def test_gcp_file_changed_during_digitize_refused(tmp_path, monkeypatch):
    from gravdigitizer import contours

    raw = tmp_path / "unbound.tif"
    _image(raw, False)
    gcps = tmp_path / "controls.json"
    gcps.write_text(
        "[[0,0,500005,6999995],[100,0,501005,6999995],[0,100,500005,6998995]]"
    )
    original = contours.extract_contours

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        gcps.write_text(gcps.read_text() + " ")
        return result

    monkeypatch.setattr(contours, "extract_contours", changed)
    out = tmp_path / "new.gpkg"
    assert (
        main(
            [
                "digitize",
                str(raw),
                "--output",
                str(out),
                "--gcps",
                str(gcps),
                "--crs",
                "EPSG:32650",
                "--no-ocr",
                "--no-auto-frame",
                "--keep-grid",
            ]
        )
        == 1
    )
    assert not out.exists()
