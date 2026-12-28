"""Independent, tolerance-based vector comparison of extracted contours.

This module is deliberately not called by raster inference. The reference is
used only here for evaluation, after extraction and export.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import isclose, isfinite
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from pyproj import CRS
from shapely import unary_union
from shapely.geometry import GeometryCollection, LineString, MultiLineString, box
from shapely.geometry.base import BaseGeometry

VectorInput = str | Path | gpd.GeoDataFrame


def _read(source: VectorInput, crs: Any) -> gpd.GeoDataFrame:
    frame = (
        source.copy() if isinstance(source, gpd.GeoDataFrame) else gpd.read_file(source)
    )
    if crs is not None:
        if frame.crs is not None and not frame.crs.equals(CRS.from_user_input(crs)):
            raise ValueError("Supplied CRS disagrees with vector layer metadata")
        if frame.crs is None:
            frame = frame.set_crs(crs)
    if frame.crs is None:
        raise ValueError("Both inputs require a known CRS for metric comparison")
    return frame


def _projected_metre(crs: CRS) -> bool:
    return (
        crs.is_projected
        and len(crs.axis_info) >= 2
        and all(isclose(ax.unit_conversion_factor, 1.0) for ax in crs.axis_info[:2])
    )


def _metric_crs(reference: gpd.GeoDataFrame, prediction: gpd.GeoDataFrame) -> CRS:
    if _projected_metre(reference.crs):
        return reference.crs
    if _projected_metre(prediction.crs):
        return prediction.crs
    if len(reference):
        return reference.estimate_utm_crs()
    if len(prediction):
        return prediction.estimate_utm_crs()
    raise ValueError("Cannot infer metric CRS for two empty non-metre layers")


def _line_parts(geom: BaseGeometry) -> Iterable[LineString]:
    if geom.is_empty:
        return
    if isinstance(geom, LineString):
        if geom.length > 0:
            yield geom
    elif isinstance(geom, (MultiLineString, GeometryCollection)):
        for part in geom.geoms:
            yield from _line_parts(part)


def _records(
    frame: gpd.GeoDataFrame,
    clip: BaseGeometry | None,
    value_scale: float = 1.0,
    value_field: str | None = None,
) -> list[tuple[LineString, float | None]]:
    values = frame[value_field] if value_field is not None else [None] * len(frame)
    result: list[tuple[LineString, float | None]] = []
    for geom, raw_value in zip(frame.geometry, values):
        if geom is None or geom.is_empty:
            continue
        if not isinstance(geom, (LineString, MultiLineString)):
            raise TypeError("Evaluation accepts only line geometries")
        if not geom.is_valid:
            raise ValueError("Evaluation input contains an invalid line")
        try:
            value = float(raw_value) * value_scale
            if not isfinite(value):
                value = None
        except (ValueError, TypeError):
            value = None
        if clip is not None:
            geom = geom.intersection(clip)
        result.extend((line, value) for line in _line_parts(geom))
    return result


def _total(records: Iterable[tuple[LineString, float | None]]) -> float:
    return float(sum(line.length for line, _ in records))


def _coverage_buffer(
    records: Iterable[tuple[LineString, float | None]], tolerance: float
) -> BaseGeometry:
    return unary_union([line.buffer(tolerance) for line, _ in records])


def _covered(
    records: Iterable[tuple[LineString, float | None]], buffer: BaseGeometry
) -> float:
    if buffer.is_empty:
        return 0.0
    return float(sum(line.intersection(buffer).length for line, _ in records))


def _value_buffers(
    records: list[tuple[LineString, float | None]], tolerance: float
) -> dict[float, BaseGeometry]:
    groups: dict[float, list[BaseGeometry]] = {}
    for line, value in records:
        if value is not None:
            groups.setdefault(value, []).append(line.buffer(tolerance))
    return {value: unary_union(geoms) for value, geoms in groups.items()}


def _label_covered(
    records: list[tuple[LineString, float | None]],
    buffers: dict[float, BaseGeometry],
    value_tolerance: float,
) -> float:
    cache: dict[float, BaseGeometry] = {}
    covered = 0.0
    for line, value in records:
        if value is None:
            continue
        if value not in cache:
            candidates = [
                buffer
                for target, buffer in buffers.items()
                if abs(target - value) <= value_tolerance
            ]
            cache[value] = unary_union(candidates)
        if not cache[value].is_empty:
            covered += line.intersection(cache[value]).length
    return float(covered)


def _ratio(numerator: float, denominator: float) -> float | None:
    if denominator <= 0:
        return None
    return float(np.clip(numerator / denominator, 0, 1))


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_contours(
    prediction: VectorInput,
    reference: VectorInput,
    *,
    tolerance_m: float = 100.0,
    value_tolerance: float = 0.01,
    prediction_crs: Any = None,
    reference_crs: Any = None,
    prediction_value_field: str | None = None,
    reference_value_field: str | None = None,
    prediction_value_scale: float = 1.0,
    reference_value_scale: float = 1.0,
    clip_to: BaseGeometry | Sequence[float] | None = None,
    clip_crs: Any = None,
    arclength_spacing_m: float | None = None,
    arclength_angle_deg: float | None = None,
) -> dict[str, Any]:
    """Report length-based spatial and label coverage, using metre distances.

    The predicted and reference lines are put into a common metric CRS. If
    supplied, ``clip_to`` is the known comparison polygon or (xmin,ymin,xmax,ymax)
    in ``clip_crs`` or the reference CRS. Without clipping, both complete layers
    are evaluated.

    Spatial precision is the predicted line length within a tolerance of any
    reference line, divided by total predicted length. Recall is the reverse.
    Label measures add an absolute mGal difference constraint; a null is not
    a match, and zero remains a legitimate value. Conditional accuracy counts
    only predicted labeled geometry near a known reference label. These are
    proximity metrics, not topological or one-to-one feature matching. Ratios
    with zero denominators are returned as None (JSON null). Value fields default
    to ``Z_mGal`` when present; select other fields explicitly. Numeric label
    scales default to one. When the input/reference uses encoded values, supply
    an explicit scale (including sign, if verified). The optional arclength
    mode applies exact maximum-cardinality matching to uniformly spaced,
    tangent-compatible samples in a local metre CRS. It adds a nested report,
    leaving all existing proximity and label metrics unchanged. The files are
    not changed.
    """
    if arclength_angle_deg is not None and arclength_spacing_m is None:
        raise ValueError("Arclength angle requires explicit arclength spacing")
    if arclength_spacing_m is not None:
        if not isfinite(arclength_spacing_m) or arclength_spacing_m <= 0:
            raise ValueError("Arclength spacing must be finite and positive")
        if arclength_angle_deg is not None and (
            not isfinite(arclength_angle_deg) or not 0 < arclength_angle_deg < 90
        ):
            raise ValueError("Arclength angle must be between zero and 90 degrees")
    if not isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("tolerance_m must be positive and finite")
    if not isfinite(value_tolerance) or value_tolerance < 0:
        raise ValueError("value_tolerance must be non-negative and finite")
    for scale in (prediction_value_scale, reference_value_scale):
        if not isfinite(scale) or scale == 0:
            raise ValueError("Value scales must be finite and nonzero")
    predicted = _read(prediction, prediction_crs)
    reference_frame = _read(reference, reference_crs)
    for label, frame, field in (
        ("Prediction", predicted, prediction_value_field),
        ("Reference", reference_frame, reference_value_field),
    ):
        if field is not None and field not in frame.columns:
            raise ValueError(f"{label} value field {field!r} is missing")
    prediction_field = (
        prediction_value_field
        if prediction_value_field is not None
        else ("Z_mGal" if "Z_mGal" in predicted.columns else None)
    )
    reference_field = (
        reference_value_field
        if reference_value_field is not None
        else ("Z_mGal" if "Z_mGal" in reference_frame.columns else None)
    )
    metric = _metric_crs(reference_frame, predicted)
    if arclength_spacing_m is not None and (
        metric is None
        or not _projected_metre(metric)
        or metric.to_epsg() == 3857
        or "pseudo-mercator" in metric.name.casefold()
    ):
        raise ValueError(
            "Arclength comparison requires a local projected metre CRS, not Web Mercator"
        )
    clip: BaseGeometry | None = None
    if clip_to is not None:
        clip = clip_to if isinstance(clip_to, BaseGeometry) else box(*clip_to)
        if clip.is_empty or not clip.is_valid or clip.area <= 0:
            raise ValueError("clip_to must be a non-empty valid area")
        clip = (
            gpd.GeoSeries([clip], crs=clip_crs or reference_frame.crs)
            .to_crs(metric)
            .iloc[0]
        )
    elif clip_crs is not None:
        raise ValueError("clip_crs is only meaningful with clip_to")
    raw_prediction = _records(
        predicted.to_crs(metric),
        None,
        prediction_value_scale,
        value_field=prediction_field,
    )
    raw_reference = _records(
        reference_frame.to_crs(metric),
        None,
        reference_value_scale,
        value_field=reference_field,
    )
    pred = (
        _records(
            predicted.to_crs(metric),
            clip,
            prediction_value_scale,
            value_field=prediction_field,
        )
        if clip is not None
        else raw_prediction
    )
    ref = (
        _records(
            reference_frame.to_crs(metric),
            clip,
            reference_value_scale,
            value_field=reference_field,
        )
        if clip is not None
        else raw_reference
    )
    arclength = None
    if arclength_spacing_m is not None:
        from gravdigitizer.arclength import compare_arclength

        arclength = compare_arclength(
            (line for line, _ in pred),
            (line for line, _ in ref),
            spacing_m=arclength_spacing_m,
            tolerance_m=tolerance_m,
            max_angle_deg=20.0 if arclength_angle_deg is None else arclength_angle_deg,
        )
        arclength["metric_crs"] = metric.to_string()
    pred_buffer = _coverage_buffer(pred, tolerance_m)
    ref_buffer = _coverage_buffer(ref, tolerance_m)
    pred_length = _total(pred)
    ref_length = _total(ref)
    pred_match = _covered(pred, ref_buffer)
    ref_match = _covered(ref, pred_buffer)
    precision = _ratio(pred_match, pred_length)
    recall = _ratio(ref_match, ref_length)

    pred_labeled = [(line, value) for line, value in pred if value is not None]
    ref_labeled = [(line, value) for line, value in ref if value is not None]
    pred_known = _total(pred_labeled)
    ref_known = _total(ref_labeled)
    pred_value_match = _label_covered(
        pred_labeled, _value_buffers(ref_labeled, tolerance_m), value_tolerance
    )
    ref_value_match = _label_covered(
        ref_labeled, _value_buffers(pred_labeled, tolerance_m), value_tolerance
    )
    # Supplementary precision proxy for an incomplete reference: coverage in
    # the buffered convex hull of known reference lines, not exhaustive truth.
    envelope = (
        unary_union([line for line, _ in ref]).convex_hull.buffer(tolerance_m)
        if ref
        else GeometryCollection()
    )
    pred_in_envelope = (
        [
            (part, value)
            for line, value in pred
            for part in _line_parts(line.intersection(envelope))
        ]
        if ref
        else []
    )
    envelope_prediction_length = _total(pred_in_envelope)
    envelope_match = _covered(pred_in_envelope, ref_buffer)
    envelope_precision = _ratio(envelope_match, envelope_prediction_length)
    label_precision = _ratio(pred_value_match, pred_known)
    label_recall = _ratio(ref_value_match, ref_known)
    pred_near_known = _covered(pred_labeled, _coverage_buffer(ref_labeled, tolerance_m))
    result = {
        "metric_crs": metric.to_string(),
        "tolerance_m": float(tolerance_m),
        "value_tolerance_mgal": float(value_tolerance),
        "prediction_value_field": prediction_field,
        "reference_value_field": reference_field,
        "prediction_value_scale": float(prediction_value_scale),
        "reference_value_scale": float(reference_value_scale),
        "clipped": clip is not None,
        "reference_coverage_fraction": _ratio(ref_length, _total(raw_reference)),
        "prediction_feature_count": len(pred),
        "reference_feature_count": len(ref),
        "prediction_length_m": pred_length,
        "reference_length_m": ref_length,
        "prediction_total_length_m": _total(raw_prediction),
        "reference_total_length_m": _total(raw_reference),
        "prediction_matched_length_m": pred_match,
        "reference_matched_length_m": ref_match,
        "precision": precision,
        "reference_completeness_assumed": False,
        "reference_envelope_precision": envelope_precision,
        "reference_envelope_prediction_length_m": envelope_prediction_length,
        "reference_envelope_matched_length_m": envelope_match,
        "reference_envelope_f1": _f1(envelope_precision, recall),
        "precision_note": (
            "Precision is a proximity ratio; unmatched lines are not proven "
            "false positives when the reference is incomplete. Envelope precision "
            "restricts prediction to the buffered convex hull of reference lines "
            "and is a proxy, not exhaustive ground truth."
        ),
        "recall": recall,
        "f1": _f1(precision, recall),
        "prediction_labeled_length_m": pred_known,
        "reference_labeled_length_m": ref_known,
        "prediction_unlabeled_length_m": max(0.0, pred_length - pred_known),
        "reference_unlabeled_length_m": max(0.0, ref_length - ref_known),
        "prediction_label_coverage": _ratio(pred_known, pred_length),
        "reference_label_coverage": _ratio(ref_known, ref_length),
        "prediction_label_matched_length_m": pred_value_match,
        "reference_label_matched_length_m": ref_value_match,
        "label_precision": label_precision,
        "label_recall": label_recall,
        "label_f1": _f1(label_precision, label_recall),
        "label_accuracy_matched": _ratio(pred_value_match, pred_near_known),
    }
    if arclength is not None:
        result["arclength_match"] = arclength
    return result
