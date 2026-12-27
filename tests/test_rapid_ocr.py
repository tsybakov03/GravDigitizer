"""RapidOCR backend contracts without optional package imports or model downloads."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gravdigitizer.labels import LabelAnchor, assign_labels, load_label_anchors
from gravdigitizer.rapid_ocr import (
    RapidLocalRecognizer,
    _review_number,
    detect_rapid_review_anchors,
)


def test_rapid_number_preserves_explicit_and_unconfirmed_sign():
    opts = {
        "value_scale": 1,
        "implicit_decimal_places": 1,
        "unsigned_sign": None,
        "value_range": (-50, 50),
        "value_step": 0.5,
        "include_unsigned_review": True,
    }
    assert _review_number("385", **opts) == (38.5, "rapid_ocr_unsigned")
    assert _review_number("-380", **opts) == (-38.0, "rapid_ocr_review")
    assert _review_number("+38.5", **opts) == (38.5, "rapid_ocr_review")
    assert _review_number("387", **opts) is None
    opts["unsigned_sign"] = -1
    assert _review_number("385", **opts) == (-38.5, "rapid_ocr_review")
    assert _review_number("+385", **opts) == (38.5, "rapid_ocr_review")


def test_tiled_rapid_detector_uses_local_patches_and_review_sources(monkeypatch):
    import gravdigitizer.rapid_ocr as backend

    patch = np.zeros((30, 70), np.uint8)

    def fake_patches(clean, **kwargs):
        assert clean.shape == (120, 120)
        assert kwargs["max_groups"] == 10
        return [patch] * 3, [(20, 30), (60, 30), (90, 30)], [False, True, True]

    seen = []
    readings = iter([("385", 0.95), ("-380", 0.91), ("+375", 0.94)])

    def mock_recognizer(pixels):
        assert isinstance(pixels, np.ndarray)
        assert pixels.shape == (46, 86)
        seen.append(pixels.shape)
        return next(readings)

    monkeypatch.setattr(backend, "_localized_patches", fake_patches)
    anchors = detect_rapid_review_anchors(
        np.full((200, 200), 255, np.uint8),
        roi=(50, 40, 170, 160),
        tile_size=128,
        max_groups=10,
        value_range=(-50, 50),
        value_step=0.5,
        implicit_decimal_places=1,
        recognizer=mock_recognizer,
    )
    assert [(a.x, a.y, a.value, a.source, a.text) for a in anchors] == [
        (70, 70, 38.5, "rapid_ocr_unsigned", "385"),
        (110, 70, -38.0, "rapid_ocr_review", "-380"),
        (140, 70, 37.5, "rapid_ocr_review", "+375"),
    ]
    assert len(seen) == 3
    lines = [[[50, 70], [80, 70]], [[95, 70], [120, 70]], [[130, 70], [160, 70]]]
    assert [a.value for a in assign_labels(lines, anchors)] == [None, None, None]


def test_all_rapid_provisional_csv_rows_require_manual_review(tmp_path):
    p = tmp_path / "raw.csv"
    for source, value in (("rapid_ocr_unsigned", 38.5), ("rapid_ocr_review", -38.5)):
        p.write_text(f"x,y,value,source\n20,20,{value},{source}\n")
        with pytest.raises(ValueError, match="provisional RapidOCR review"):
            load_label_anchors(p)
        anchor = LabelAnchor(20, 20, value, 1.0, source)
        assert assign_labels([[[0, 20], [100, 20]]], [anchor])[0].value is None
    p.write_text("x,y,value,source\n20,20,-38.5,manual\n")
    assert load_label_anchors(p)[0].value == -38.5


def test_optional_recognizer_config_is_local_and_cpu_only(monkeypatch, tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"mock")
    telemetry = []
    observed = {}
    fake_ort = SimpleNamespace(disable_telemetry_events=lambda: telemetry.append(True))

    class FakeRapid:
        def __init__(self, *, params):
            observed.update(params)

        def __call__(self, pixels, **kwargs):
            assert isinstance(pixels, np.ndarray)
            assert pixels.shape == (60, 100, 3)
            assert kwargs == {"use_det": False, "use_cls": False, "use_rec": True}
            return SimpleNamespace(txts=("-385",), scores=(0.95,))

    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(
        sys.modules,
        "rapidocr",
        SimpleNamespace(
            __file__=str(tmp_path / "__init__.py"),
            RapidOCR=FakeRapid,
            EngineType=SimpleNamespace(ONNXRUNTIME="cpu"),
        ),
    )
    engine = RapidLocalRecognizer(threads=1, model_path=model)
    assert telemetry == [True]
    assert observed["Rec.model_path"] == str(model)
    assert observed["EngineConfig.onnxruntime.intra_op_num_threads"] == 1
    assert observed["EngineConfig.onnxruntime.use_cuda"] is False
    assert observed["Global.use_det"] is False
    assert engine(np.zeros((60, 100), np.uint8)) == ("-385", 0.95)
    with pytest.raises(
        RuntimeError, match="Local RapidOCR recognition ONNX model not found"
    ):
        RapidLocalRecognizer(model_path=tmp_path / "missing.onnx")
    with pytest.raises(ValueError):
        engine(np.zeros((600, 600), np.uint8))
