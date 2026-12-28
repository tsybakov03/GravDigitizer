"""Optional, local CPU RapidOCR recognition of contour-label candidates.

Install explicitly with `pip install rapidocr==3.10.1 onnxruntime==1.32.0`.
The bundled PP-OCRv6 small recognition ONNX model is used with a local
NumPy patch; no image URL, remote API, or automatic fallback upload.
All output is provisional for human review, never automatic Z_mGal.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from gravdigitizer.labels import (
    LabelAnchor,
    _localized_patches,
    _paper_u8,
    _parse_ocr_number,
    _remove_long_components,
    _unsigned_review_magnitude,
)


class RapidLocalRecognizer:
    """Lazy optional ONNX CPU recognizer with strict local-model requirement."""

    def __init__(self, *, threads: int = 1, model_path: str | Path | None = None):
        if threads not in (1, 2):
            raise ValueError("RapidOCR threads must be 1 or 2")
        try:
            import onnxruntime
            import rapidocr
            from rapidocr import RapidOCR
        except ImportError as error:
            raise RuntimeError(
                "Optional local RapidOCR requires rapidocr and onnxruntime; "
                "install the project's RapidOCR extra or these official packages"
            ) from error
        onnxruntime.disable_telemetry_events()
        default_model = (
            Path(rapidocr.__file__).parent / "models" / "PP-OCRv6_rec_small.onnx"
        )
        model = Path(model_path) if model_path is not None else default_model
        if not model.is_file() or model.suffix.lower() != ".onnx":
            raise RuntimeError(
                "Local RapidOCR recognition ONNX model not found; install a "
                "RapidOCR release with the bundled PP-OCRv6 small model"
            )
        # No GPU providers, detector, classifier, remote image loader or
        # implicit model download. Explicit model_path points to verified local file.
        try:
            self._engine = RapidOCR(
                params={
                    "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                    "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                    "EngineConfig.onnxruntime.use_cuda": False,
                    "EngineConfig.onnxruntime.use_dml": False,
                    "EngineConfig.onnxruntime.use_cann": False,
                    "EngineConfig.onnxruntime.use_coreml": False,
                    "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
                    "Global.log_level": "warning",
                    "Global.use_det": False,
                    "Global.use_cls": False,
                    "Global.text_score": 0.0,
                    "Rec.engine_type": rapidocr.EngineType.ONNXRUNTIME,
                    "Rec.model_path": str(model.resolve()),
                }
            )
        except (ValueError, TypeError, RuntimeError) as error:
            raise RuntimeError(
                f"Unable to initialize local RapidOCR: {error}"
            ) from error

    def __call__(self, patch: np.ndarray) -> tuple[str, float] | None:
        """Recognize one already-oriented local grayscale uint8 patch."""
        array = np.asarray(patch)
        if array.dtype != np.uint8 or array.ndim != 2 or not array.size:
            raise ValueError("RapidOCR requires a nonempty uint8 grayscale patch")
        if max(array.shape) > 512:
            raise ValueError("Only bounded label patches up to 512 px are accepted")
        # RapidOCR NumPy inputs are BGR; grayscale simply repeats the channel.
        pixels = np.repeat(array[..., None], 3, axis=2)
        try:
            result = self._engine(pixels, use_det=False, use_cls=False, use_rec=True)
        except (ValueError, RuntimeError) as error:
            raise RuntimeError(f"Local RapidOCR recognition failed: {error}") from error
        texts, scores = result.txts, result.scores
        if texts is None or scores is None or len(texts) != 1 or len(scores) != 1:
            return None
        text_value, confidence = str(texts[0]).strip(), float(scores[0])
        if not text_value or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            return None
        return text_value, confidence


def _review_number(
    word,
    *,
    value_scale,
    implicit_decimal_places,
    unsigned_sign,
    value_range,
    value_step,
    include_unsigned_review,
):
    """Return (physical value or provisional magnitude, provisional source)."""
    text = str(word).strip()
    signed = _parse_ocr_number(
        text,
        value_scale=value_scale,
        implicit_decimal_places=implicit_decimal_places,
        unsigned_sign=unsigned_sign,
        value_range=value_range,
        value_step=value_step,
    )
    if signed is not None:
        return signed, "rapid_ocr_review"
    if include_unsigned_review and unsigned_sign is None:
        magnitude = _unsigned_review_magnitude(
            text,
            value_scale=value_scale,
            implicit_decimal_places=implicit_decimal_places,
            value_range=value_range,
            value_step=value_step,
        )
        if magnitude is not None:
            return magnitude, "rapid_ocr_unsigned"
    return None


def _choose_review_readings(
    anchors: list[LabelAnchor], radius: float = 15.0
) -> list[LabelAnchor]:
    """Suppress duplicates; conflicting similarly confident readings are omitted."""
    groups: list[list[LabelAnchor]] = []
    for candidate in sorted(anchors, key=lambda a: -a.confidence):
        group = next(
            (
                g
                for g in groups
                if math.hypot(candidate.x - g[0].x, candidate.y - g[0].y) <= radius
            ),
            None,
        )
        if group is None:
            groups.append([candidate])
        else:
            group.append(candidate)
    result = []
    for group in groups:
        best = group[0]
        # All are review-only. Prefer explicit signed text if it agrees with
        # the magnitude and is at essentially the same recognition confidence.
        signed = [
            a
            for a in group
            if a.source == "rapid_ocr_review"
            and abs(abs(a.value) - abs(best.value)) <= 1e-7
            and a.confidence >= best.confidence - 0.05
        ]
        if signed:
            best = signed[0]
        for other in group:
            incompatible = abs(abs(other.value) - abs(best.value)) > 1e-7
            incompatible |= (
                best.source == other.source == "rapid_ocr_review"
                and not math.isclose(best.value, other.value, abs_tol=1e-7)
            )
            if incompatible and other.confidence >= best.confidence - 0.05:
                break
        else:
            result.append(best)
    return sorted(result, key=lambda a: (a.y, a.x))


def detect_rapid_review_anchors(
    image: np.ndarray,
    *,
    min_confidence: float = 0.8,
    review_min_confidence: float | None = None,
    value_range: tuple[float, float] | None = None,
    value_step: float | None = None,
    value_scale: float = 1.0,
    implicit_decimal_places: int = 0,
    unsigned_sign: int | None = None,
    include_unsigned_review: bool = True,
    roi: tuple[int, int, int, int] | None = None,
    max_groups: int = 200,
    tile_size: int = 1024,
    threads: int = 1,
    recognizer: Callable[[np.ndarray], tuple[str, float] | None] | None = None,
) -> list[LabelAnchor]:
    """Find bounded, oriented glyph patches in tiled input and review OCR locally.

    This supplementary recognizer detects three isolated glyphs and possible
    sign ink, not arbitrary map text. All results are explicitly review-only:
    rapid_ocr_unsigned requires sign confirmation; rapid_ocr_review contains a
    provisional signed value. Neither source can assign Z_mGal automatically.
    Pixel coordinates refer to the supplied working raster. The model sees
    only small, local NumPy patches, never the source file or remote URI.
    """
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between zero and one")
    threshold = (
        min_confidence if review_min_confidence is None else review_min_confidence
    )
    if not 0 <= threshold <= 1:
        raise ValueError("review_min_confidence must be between zero and one")
    if threads not in (1, 2):
        raise ValueError("RapidOCR threads must be 1 or 2")
    if not isinstance(max_groups, int) or max_groups <= 0 or max_groups > 1000:
        raise ValueError("max_groups must be an integer from 1 to 1000")
    if not isinstance(tile_size, int) or not 128 <= tile_size <= 2048:
        raise ValueError("tile_size must be an integer from 128 to 2048")
    if unsigned_sign not in (None, -1, 1) or isinstance(unsigned_sign, bool):
        raise ValueError("unsigned_sign must be -1, 1 or None")
    if (
        not isinstance(implicit_decimal_places, int)
        or not 0 <= implicit_decimal_places <= 6
    ):
        raise ValueError("implicit_decimal_places must be an integer from 0 to 6")
    if not math.isfinite(value_scale) or value_scale <= 0:
        raise ValueError("value_scale must be positive and finite")
    if value_step is not None and (not math.isfinite(value_step) or value_step <= 0):
        raise ValueError("value_step must be a positive finite number")
    if value_range is not None and (
        len(value_range) != 2
        or not all(math.isfinite(v) for v in value_range)
        or value_range[0] > value_range[1]
    ):
        raise ValueError("value_range must be an ordered pair of finite numbers")
    pixels = np.asarray(image)
    if pixels.ndim not in (2, 3) or not pixels.size:
        raise ValueError("image must be nonempty grayscale or RGB")
    h, w = pixels.shape[:2]
    x0, y0, x1, y1 = (0, 0, w, h) if roi is None else roi
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("ROI is outside the raster")
    import cv2

    # Keep optional local backend resource use bounded.
    cv2.setNumThreads(threads)
    read = RapidLocalRecognizer(threads=threads) if recognizer is None else recognizer
    tile_count = math.ceil((x1 - x0) / tile_size) * math.ceil((y1 - y0) / tile_size)
    # Reserve evenly distributed candidate budgets so one dense tile cannot
    # consume the entire sheet's review allocation.
    base, extra = divmod(max_groups, tile_count)
    anchors = []
    margin = min(64, tile_size // 4)
    for tile_index, (cy, cx) in enumerate(
        (y, x) for y in range(y0, y1, tile_size) for x in range(x0, x1, tile_size)
    ):
        budget = base + (tile_index < extra)
        if not budget:
            continue
        tx0, ty0 = max(x0, cx - margin), max(y0, cy - margin)
        tx1, ty1 = min(x1, cx + tile_size + margin), min(y1, cy + tile_size + margin)
        tile = _paper_u8(pixels[ty0:ty1, tx0:tx1])
        clean = _remove_long_components(tile)
        patches, locations, _ = _localized_patches(
            clean,
            max_groups=budget,
            reference_side=max(h, w),
            core_bounds=(
                cx - tx0,
                cy - ty0,
                min(x1, cx + tile_size) - tx0,
                min(y1, cy + tile_size) - ty0,
            ),
        )
        for patch, (lx, ly) in zip(patches, locations, strict=True):
            x, y = tx0 + lx, ty0 + ly
            # Overlap gives boundary glyphs context, but each candidate can
            # be recognized only once from its corresponding core tile.
            if not (
                cx <= x < min(x1, cx + tile_size) and cy <= y < min(y1, cy + tile_size)
            ):
                continue
            # Re-pad tightly clipped components for the sequence recognizer.
            local = cv2.copyMakeBorder(
                patch, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255
            )
            result = read(local)
            if result is None:
                continue
            text, confidence = result
            confidence = float(confidence)
            if not math.isfinite(confidence) or not threshold <= confidence <= 1:
                continue
            parsed = _review_number(
                text,
                value_scale=value_scale,
                implicit_decimal_places=implicit_decimal_places,
                unsigned_sign=unsigned_sign,
                value_range=value_range,
                value_step=value_step,
                include_unsigned_review=include_unsigned_review,
            )
            if parsed is None:
                continue
            value, source = parsed
            anchors.append(
                LabelAnchor(float(x), float(y), value, confidence, source, str(text))
            )
    return _choose_review_readings(anchors)
