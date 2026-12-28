"""Conservative contour label OCR and pixel-space value association."""

from __future__ import annotations

import csv
import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_OCR_REVIEW_SCHEMA = "gravdigitizer.ocr-review.v1"

_PROVISIONAL_SOURCES = frozenset(
    {"ocr_unsigned", "rapid_ocr_unsigned", "rapid_ocr_review"}
)


@dataclass(frozen=True)
class LabelAnchor:
    """A number at x=column, y=row, zero-based pixel center."""

    x: float
    y: float
    value: float
    confidence: float = 1.0
    source: str = "manual"
    text: str | None = None

    def __post_init__(self):
        if not all(
            math.isfinite(float(v))
            for v in (self.x, self.y, self.value, self.confidence)
        ):
            raise ValueError("anchor coordinates, value and confidence must be finite")
        if not 0 <= self.confidence <= 1:
            raise ValueError("anchor confidence must be between zero and one")


@dataclass(frozen=True)
class LabelAssignment:
    value: float | None
    confidence: float
    source: str
    reason: str


def load_label_anchors(path: str | Path) -> list[LabelAnchor]:
    """Read CSV x,y,value[,confidence] or JSON array of anchor objects."""
    path = Path(path)
    if path.suffix.casefold() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            if data.get("schema") == _OCR_REVIEW_SCHEMA:
                raise ValueError("provisional RapidOCR review file: approve and export as manual")
            data = data.get("anchors")
        if not isinstance(data, list):
            raise ValueError("JSON label file must contain an array of anchors")
    elif path.suffix.casefold() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if "ocr_review_schema" in (reader.fieldnames or []):
                raise ValueError("provisional RapidOCR review file: approve and export as manual")
            data = list(reader)
    else:
        raise ValueError("label file must be .csv or .json")
    anchors = []
    for index, row in enumerate(data, 1):
        try:
            if not isinstance(row, dict):
                raise TypeError("anchor must be an object")
            source = str(row.get("source", "")).strip().lower()
            if source in _PROVISIONAL_SOURCES:
                kind = "unsigned OCR" if source == "ocr_unsigned" else "RapidOCR review"
                raise ValueError(
                    f"provisional {kind} anchor: review its value and sign and export as manual"
                )
            conf = row.get("confidence", 1.0)
            if conf in ("", None):
                conf = 1.0
            anchors.append(
                LabelAnchor(
                    float(row["x"]),
                    float(row["y"]),
                    float(str(row["value"]).replace(",", ".")),
                    float(conf),
                    "manual",
                )
            )
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError(f"invalid label row {index}: {error}") from error
    return anchors


def _parse_ocr_number(
    text,
    *,
    value_scale=1.0,
    implicit_decimal_places=0,
    unsigned_sign=None,
    value_range=None,
    value_step=None,
):
    """Normalize OCR spelling and explicit/implicit decimal and sign rules.

    Without a confirmed map-wide unsigned sign convention, an unsigned OCR
    number is not safely interpretable. Explicit + and - are never overridden.
    """
    if unsigned_sign not in (None, -1, 1) or isinstance(unsigned_sign, bool):
        raise ValueError("unsigned_sign must be -1, 1 or None")
    if not math.isfinite(value_scale) or value_scale <= 0:
        raise ValueError("value_scale must be positive and finite")
    text = (
        text.strip()
        .replace("−", "-")
        .replace("–", "-")
        .replace("·", ".")
        .replace("∙", ".")
        .replace(",", ".")
    )
    # OCR may separate a unary sign from the first digit.
    text = re.sub(r"^([+-])\s+(?=[0-9])", r"\1", text)
    if not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", text):
        return None
    if len(re.sub(r"[^0-9]", "", text)) > 5:
        return None
    explicit_sign = text.startswith(("+", "-"))
    if not explicit_sign and unsigned_sign is None:
        return None
    value = float(text)
    if not explicit_sign:
        value *= unsigned_sign
    if "." not in text:
        value /= 10**implicit_decimal_places
    value *= value_scale
    if value_range is not None and not value_range[0] <= value <= value_range[1]:
        return None
    if value_step is not None and not math.isclose(
        value / value_step, round(value / value_step), abs_tol=1e-6
    ):
        return None
    return value


def _paper_u8(image: np.ndarray) -> np.ndarray:
    """Normalize grayscale, RGB, 1-bit or palette 0 ink/1 paper/16 exterior."""
    import cv2

    values = np.asarray(image)
    if values.ndim == 3:
        if values.shape[2] == 1:
            values = values[..., 0]
        elif values.shape[2] in (3, 4):
            if values.shape[2] == 4:
                values = values[..., :3].copy()
                values[np.asarray(image[..., 3]) == 0] = np.nanmax(values)
            values = np.mean(values.astype(np.float32), axis=-1)
        else:
            raise ValueError("unsupported raster channel count")
    if values.ndim != 2 or not values.size:
        raise ValueError("image must be nonempty grayscale or RGB")
    values = values.astype(np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.full(values.shape, 255, np.uint8)
    lo, hi = float(np.min(values[finite])), float(np.max(values[finite]))
    if lo == hi:
        return np.full(values.shape, 255, np.uint8)
    if not np.any(
        (values[finite] != 0) & (values[finite] != 1) & (values[finite] != 16)
    ):
        gray = np.where(values == 0, 0, 255).astype(np.uint8)
        return 255 - gray if np.mean(gray == 0) > 0.5 else gray
    gray = np.clip((values - lo) * (255 / (hi - lo)), 0, 255)
    gray[~finite] = 255
    _, paper = cv2.threshold(
        gray.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    if np.mean(paper == 0) > 0.55:
        paper = 255 - paper
    return paper


def _remove_long_components(paper):
    import cv2

    _, components, stats, _ = cv2.connectedComponentsWithStats(255 - paper, 8)
    limit = max(40, min(160, round(max(paper.shape) * 0.025)))
    area = stats[:, cv2.CC_STAT_AREA]
    span = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = (span <= limit) & (area >= 4) & (area <= max(1200, limit**2 / 3))
    keep[0] = False
    return np.where(keep[components], 0, 255).astype(np.uint8)


def _rotate_bound(image, angle):
    import cv2

    height, width = image.shape
    center = (width / 2, height / 2)
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    nw = math.ceil(height * abs(m[0, 1]) + width * abs(m[0, 0]))
    nh = math.ceil(height * abs(m[0, 0]) + width * abs(m[0, 1]))
    m[0, 2] += nw / 2 - center[0]
    m[1, 2] += nh / 2 - center[1]
    result = cv2.warpAffine(
        image, m, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=255
    )
    return result, cv2.invertAffineTransform(m)


def _deduplicate_anchors(anchors, radius=15.0):
    groups = []
    for candidate in sorted(anchors, key=lambda a: -a.confidence):
        group = next(
            (
                group
                for group in groups
                if math.hypot(candidate.x - group[0].x, candidate.y - group[0].y)
                <= radius
            ),
            None,
        )
        if group is None:
            groups.append([candidate])
        else:
            group.append(candidate)
    accepted = []
    for group in groups:
        # A provisional unsigned magnitude is never a competing accepted sign.
        # Keep a valid signed OCR reading if present. Otherwise surface a
        # review magnitude only if provisional readings agree with each other.
        signed = [a for a in group if a.source != "ocr_unsigned"]
        provisional = [a for a in group if a.source == "ocr_unsigned"]
        if signed:
            best = signed[0]
            if all(math.isclose(a.value, best.value, abs_tol=1e-7) for a in signed):
                accepted.append(best)
                continue
        if provisional:
            best = provisional[0]
            if all(
                math.isclose(a.value, best.value, abs_tol=1e-7) for a in provisional
            ):
                accepted.append(best)
    return sorted(accepted, key=lambda a: (a.y, a.x))


def _localized_patches(
    clean, *, max_groups=1000, reference_side=None, core_bounds=None
):
    """Extract oriented three-glyph candidate patches in local pixel units.

    Used by local Tesseract and optional RapidOCR. Sign-like neighboring ink
    is kept with the candidate; no numerical interpretation happens here.
    Optional half-open local core bounds filter the middle-component centroid
    before the rank budget. Context outside this core contributes glyph ink
    but cannot consume the owning tile's proposal quota.
    """
    import cv2
    from scipy.spatial import cKDTree

    if core_bounds is not None:
        if (
            not isinstance(core_bounds, (tuple, list))
            or len(core_bounds) != 4
            or any(type(v) is not int for v in core_bounds)
        ):
            raise ValueError("core_bounds must be four integer local coordinates")
        cx0, cy0, cx1, cy1 = core_bounds
        h, w = clean.shape[:2]
        if not (0 <= cx0 < cx1 <= w and 0 <= cy0 < cy1 <= h):
            raise ValueError(
                "core_bounds must be an ordered nonempty in-tile rectangle"
            )
    _, components, stats, cents = cv2.connectedComponentsWithStats(255 - clean, 8)
    height, width = stats[:, 3], stats[:, 2]
    spans = np.maximum(height, width)
    area = stats[:, 4]
    density = area / np.maximum(width * height, 1)
    if reference_side is None:
        reference_side = max(clean.shape)
    upper = max(30, min(80, round(reference_side * 0.013)))
    lower = max(7, round(reference_side * 0.0025))
    ids = np.flatnonzero(
        (spans >= lower)
        & (spans <= upper)
        & (np.minimum(height, width) >= 4)
        & (area >= 20)
        & (area <= max(600, upper**2 / 4))
        & (density >= 0.13)
        & (density <= 0.85)
    )
    if len(ids) < 3:
        return [], [], []
    tree = cKDTree(cents[ids])
    candidates = {}
    for j in ids:
        pos, size = cents[j], spans[j]
        neighbors = []
        for n in tree.query_ball_point(pos, size * 1.7):
            i = int(ids[n])
            if i == j:
                continue
            distance = float(np.linalg.norm(cents[i] - pos))
            if distance < size * 0.40 or not size * 0.6 <= spans[i] <= size * 1.6:
                continue
            neighbors.append((i, distance))
        for index, (i, d1) in enumerate(neighbors):
            for k, d2 in neighbors[index + 1 :]:
                balance = min(d1, d2) / max(d1, d2)
                if balance < 0.55:
                    continue
                cosine = float(np.dot(cents[i] - pos, cents[k] - pos) / (d1 * d2))
                if cosine > -0.86:
                    continue
                quality = -cosine + balance
                key = tuple(sorted((i, int(j), k)))
                if key not in candidates or quality > candidates[key][0]:
                    candidates[key] = (quality, i, int(j), k)
    patches = []
    locations = []
    small_ids = np.flatnonzero(
        (area >= 4) & (area <= 700) & (spans >= 3) & (spans <= upper)
    )
    all_tree = cKDTree(cents[small_ids]) if len(small_ids) else None
    possible_signs = []
    ranked = sorted(candidates.values(), reverse=True)
    if core_bounds is not None:
        ranked = [
            item
            for item in ranked
            if cx0 <= cents[item[2], 0] < cx1 and cy0 <= cents[item[2], 1] < cy1
        ]
    for _, i, j, k in ranked[:max_groups]:
        glyph_ids = (i, j, k)
        vector = cents[k] - cents[i]
        if vector[0] < 0:
            vector = -vector
        length = float(np.linalg.norm(vector))
        if length == 0:
            continue
        unit = vector / length
        angle = math.degrees(math.atan2(vector[1], vector[0]))
        typical_span = float(np.median(spans[list(glyph_ids)]))
        typical_area = float(np.median(area[list(glyph_ids)]))
        for orientation, direction in ((angle, unit), (angle + 180, -unit)):
            # Recover a short adjacent component before first digit; including
            # it in the rotated OCR patch avoids discarding an explicit sign.
            first = min(glyph_ids, key=lambda c: float(np.dot(cents[c], direction)))
            nearby = (
                []
                if all_tree is None
                else all_tree.query_ball_point(cents[first], typical_span * 1.35)
            )
            sign_ids = []
            for n in nearby:
                candidate = int(small_ids[n])
                if (
                    candidate in glyph_ids
                    or area[candidate] > typical_area * 0.80
                    or spans[candidate] > typical_span * 1.05
                ):
                    continue
                delta = cents[candidate] - cents[first]
                along = float(np.dot(delta, direction))
                across = float(np.linalg.norm(delta - along * direction))
                if (
                    -1.35 * typical_span <= along <= -0.32 * typical_span
                    and across <= typical_span * 0.43
                ):
                    sign_ids.append(candidate)
            # If sign-like ink is present but OCR omits it, discard this local
            # reading. The general OCR pass can still recognize unsigned labels
            # under the confirmed map convention.
            included = (*glyph_ids, *sign_ids)
            coords = stats[list(included), :4]
            xa, ya = np.maximum(coords[:, :2].min(axis=0) - 2, 0)
            xb, yb = np.minimum(
                (coords[:, :2] + coords[:, 2:]).max(axis=0) + 2,
                [clean.shape[1], clean.shape[0]],
            )
            patch = np.where(
                np.isin(components[ya:yb, xa:xb], included), 0, 255
            ).astype(np.uint8)
            rotated, _ = _rotate_bound(patch, orientation)
            rows, cols = np.where(rotated == 0)
            if not len(rows):
                continue
            glyphs = rotated[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
            scale = min(54 / glyphs.shape[0], 130 / glyphs.shape[1])
            size = (
                max(1, round(glyphs.shape[1] * scale)),
                max(1, round(glyphs.shape[0] * scale)),
            )
            patches.append(cv2.resize(glyphs, size, interpolation=cv2.INTER_CUBIC))
            possible_signs.append(bool(sign_ids))
            x, y = cents[j]
            locations.append((float(x), float(y)))
    return patches, locations, possible_signs


def _localized_candidates(
    clean,
    pytesseract,
    *,
    min_confidence,
    value_scale,
    implicit_decimal_places,
    unsigned_sign,
    value_range,
    value_step,
    timeout,
    max_groups=1000,
):
    """Rotate isolated collinear digit groups for an explicit sign convention."""
    patches, locations, possible_signs = _localized_patches(
        clean, max_groups=max_groups
    )
    anchors = []
    cell_width, cell_height, columns = 170, 100, 7
    batch_size = 280
    for start in range(0, len(patches), batch_size):
        batch = patches[start : start + batch_size]
        rows = math.ceil(len(batch) / columns)
        canvas = np.full((rows * cell_height, columns * cell_width), 255, np.uint8)
        for index, patch in enumerate(batch):
            row, col = divmod(index, columns)
            y = row * cell_height + (cell_height - patch.shape[0]) // 2
            x = col * cell_width + (cell_width - patch.shape[1]) // 2
            canvas[y : y + patch.shape[0], x : x + patch.shape[1]] = patch
        try:
            data = pytesseract.image_to_data(
                canvas,
                config="--psm 11",
                output_type=pytesseract.Output.DICT,
                timeout=timeout,
            )
        except (pytesseract.TesseractNotFoundError, RuntimeError) as error:
            raise RuntimeError(f"local Tesseract patch OCR failed: {error}") from error
        for n, word in enumerate(data["text"]):
            confidence = float(data["conf"][n]) / 100
            word = _signed_word(data, n, min_confidence=max(0.82, min_confidence))
            if confidence < max(0.82, min_confidence) or not re.fullmatch(
                r"[+\-−–]?[0-9]{3}", word
            ):
                continue
            value = _parse_ocr_number(
                word,
                value_scale=value_scale,
                implicit_decimal_places=implicit_decimal_places,
                unsigned_sign=unsigned_sign,
                value_range=value_range,
                value_step=value_step,
            )
            if value is None:
                continue
            xmid = data["left"][n] + data["width"][n] / 2
            ymid = data["top"][n] + data["height"][n] / 2
            idx = int(ymid // cell_height) * columns + int(xmid // cell_width)
            if idx >= len(batch):
                continue
            if possible_signs[start + idx] and not word.startswith(
                ("+", "-", "−", "–")
            ):
                continue
            if int(data["left"][n] // cell_width) != int(
                (data["left"][n] + data["width"][n] - 1) // cell_width
            ):
                continue
            x, y = locations[start + idx]
            anchors.append(LabelAnchor(x, y, value, confidence, "ocr", word))
    return anchors


def _signed_word(data, index, *, min_confidence: float = 0.65):
    """Recover a separate OCR sign word immediately preceding a numeric word."""
    word = str(data["text"][index]).strip()
    if not re.fullmatch(r"[0-9]+(?:[.,·∙][0-9]+)?", word):
        return word
    left, top = data["left"][index], data["top"][index]
    height = data["height"][index]
    candidates = []
    # Tesseract sparse text often gives disconnected signs a separate word box.
    # Require nearby sign glyph, vertical alignment, and distinct bounding boxes.
    for j in range(max(0, index - 4), min(len(data["text"]), index + 5)):
        if j == index:
            continue
        sign = str(data["text"][j]).strip()
        if sign not in ("+", "-", "−", "–"):
            continue
        right = data["left"][j] + data["width"][j]
        delta = left - right
        cy = data["top"][j] + data["height"][j] / 2
        if -1 <= delta <= max(4, height * 0.45) and abs(cy - (top + height / 2)) <= max(
            3, height * 0.45
        ):
            # Low-confidence detached sign evidence may mean the recognized
            # sign is wrong. Do not ignore it and impose the map convention.
            if float(data["conf"][j]) < 100 * min_confidence:
                return ""
            candidates.append((delta, sign))
    if not candidates:
        return word
    signs = {v.replace("−", "-").replace("–", "-") for _, v in candidates}
    if len(signs) != 1:
        return ""  # contradictory sign evidence; report no value
    return next(iter(signs)) + word


def _unsigned_review_magnitude(
    word, *, value_scale, implicit_decimal_places, value_range, value_step
):
    """Provisional magnitude only; no sign inference or contour assignment."""
    # Do not silently strip a recognized sign from an out-of-range label.
    if not re.fullmatch(r"[0-9]+(?:[.,·∙][0-9]+)?", str(word).strip()):
        return None
    for sign in (1, -1):
        possible = _parse_ocr_number(
            word,
            value_scale=value_scale,
            implicit_decimal_places=implicit_decimal_places,
            unsigned_sign=sign,
            value_range=value_range,
            value_step=value_step,
        )
        if possible is not None:
            return abs(possible)
    return None


def detect_label_anchors(
    image: np.ndarray,
    *,
    min_confidence: float = 0.65,
    value_range: tuple[float, float] | None = None,
    value_step: float | None = None,
    value_scale: float = 1.0,
    implicit_decimal_places: int = 0,
    unsigned_sign: int | None = None,
    include_unsigned_review: bool = False,
    review_min_confidence: float | None = None,
    roi: tuple[int, int, int, int] | None = None,
    angles: Sequence[float] = (0, 30, -30, 60, -60, 90, -90),
    max_side: int = 5500,
    timeout: float = 40.0,
    localized: bool = True,
) -> list[LabelAnchor]:
    """Read OCR candidates in original image pixels. Values stay in printed
    convention except explicit scaling/implicit decimal controls. If
    unsigned_sign is None, unsigned labels are rejected rather than guessed;
    otherwise -1 or +1 applies only to labels without an OCR-recognized sign.
    With include_unsigned_review=True and no sign convention, unsigned OCR
    candidates retain a provisional positive magnitude and source
    "ocr_unsigned" for review. These are never assigned to a contour.
    Set review_min_confidence below min_confidence to broaden only unsigned
    review candidates; the auto-accepted signed confidence threshold is
    unchanged. None uses the same threshold for both.
    OCR failures raise RuntimeError; a successful pass with no valid labels
    returns []."""
    import cv2

    try:
        import pytesseract
    except ImportError as error:
        raise RuntimeError(
            "OCR requires optional pytesseract and local Tesseract"
        ) from error
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between zero and one")
    if review_min_confidence is None:
        review_min_confidence = min_confidence
    if not 0 <= review_min_confidence <= 1:
        raise ValueError("review_min_confidence must be between zero and one")
    if not math.isfinite(value_scale) or value_scale <= 0:
        raise ValueError("value_scale must be positive and finite")
    if unsigned_sign not in (None, -1, 1) or isinstance(unsigned_sign, bool):
        raise ValueError("unsigned_sign must be -1, 1 or None")
    if (
        not isinstance(implicit_decimal_places, int)
        or not 0 <= implicit_decimal_places <= 6
    ):
        raise ValueError("implicit_decimal_places must be an integer from 0 to 6")
    if value_step is not None and (not math.isfinite(value_step) or value_step <= 0):
        raise ValueError("value_step must be a positive finite number")
    if value_range is not None and (
        len(value_range) != 2
        or not all(math.isfinite(v) for v in value_range)
        or value_range[0] > value_range[1]
    ):
        raise ValueError("value_range must be an ordered pair of finite numbers")
    if max_side < 100:
        raise ValueError("max_side must be at least 100")
    values = np.asarray(image)
    if values.ndim not in (2, 3):
        raise ValueError("OCR image must be grayscale or RGB")
    h, w = values.shape[:2]
    x0, y0, x1, y1 = (0, 0, w, h) if roi is None else roi
    if not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h:
        raise ValueError("ROI is outside the raster")
    crop = values[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    ratio = min(1.0, max_side / max(ch, cw))
    if ratio < 1:
        crop = cv2.resize(
            crop.astype(np.uint8) if crop.dtype == bool else crop,
            (round(cw * ratio), round(ch * ratio)),
            interpolation=cv2.INTER_NEAREST,
        )
    clean = _remove_long_components(_paper_u8(crop))
    scale_x = cw / clean.shape[1]
    scale_y = ch / clean.shape[0]
    anchors = []
    for angle in angles:
        rotated, inverse = _rotate_bound(clean, angle)
        try:
            data = pytesseract.image_to_data(
                rotated,
                config="--psm 11",
                output_type=pytesseract.Output.DICT,
                timeout=timeout,
            )
        except (pytesseract.TesseractNotFoundError, RuntimeError) as error:
            raise RuntimeError(f"local Tesseract OCR failed: {error}") from error
        for i, word in enumerate(data["text"]):
            confidence = float(data["conf"][i]) / 100
            eligible_for_review = (
                include_unsigned_review
                and unsigned_sign is None
                and confidence >= review_min_confidence
            )
            eligible_for_assignment = confidence >= min_confidence
            if not (eligible_for_assignment or eligible_for_review):
                continue
            original_word = str(word).strip()
            word = _signed_word(data, i, min_confidence=min_confidence)
            # A lower review confidence must never make even explicitly signed
            # readings eligible for automatic assignment.
            value = None
            if eligible_for_assignment:
                value = _parse_ocr_number(
                    word,
                    value_scale=value_scale,
                    implicit_decimal_places=implicit_decimal_places,
                    unsigned_sign=unsigned_sign,
                    value_range=value_range,
                    value_step=value_step,
                )
            source = "ocr"
            if value is None and eligible_for_review:
                # The original OCR word may have ambiguous detached sign
                # evidence; keep it as review-only, never as a signed label.
                review_word = original_word if not word else word
                value = _unsigned_review_magnitude(
                    review_word,
                    value_scale=value_scale,
                    implicit_decimal_places=implicit_decimal_places,
                    value_range=value_range,
                    value_step=value_step,
                )
                if value is not None:
                    source, word = "ocr_unsigned", review_word
            if value is None:
                continue
            point = np.array(
                [
                    data["left"][i] + data["width"][i] / 2,
                    data["top"][i] + data["height"][i] / 2,
                    1.0,
                ]
            )
            x, y = inverse @ point
            wx = x0 + x * scale_x
            wy = y0 + y * scale_y
            if x0 <= wx < x1 and y0 <= wy < y1:
                anchors.append(
                    LabelAnchor(float(wx), float(wy), value, confidence, source, word)
                )
    # Local patch OCR supplements sparse OCR only with a known sign convention
    # and a one-sided range verifying that convention.
    local_range_matches = value_range is not None and (
        (unsigned_sign == -1 and value_range[1] <= 0)
        or (unsigned_sign == 1 and value_range[0] >= 0)
    )
    if localized and local_range_matches:
        local = _localized_candidates(
            clean,
            pytesseract,
            min_confidence=min_confidence,
            value_scale=value_scale,
            implicit_decimal_places=implicit_decimal_places,
            unsigned_sign=unsigned_sign,
            value_range=value_range,
            value_step=value_step,
            timeout=timeout,
        )
        for anchor in local:
            anchors.append(
                LabelAnchor(
                    x0 + anchor.x * scale_x,
                    y0 + anchor.y * scale_y,
                    anchor.value,
                    anchor.confidence,
                    "ocr",
                    anchor.text,
                )
            )
    return _deduplicate_anchors(anchors, radius=max(8.0, 15.0 / ratio))


def _polyline_distance(line, point):
    if len(line) == 1:
        return float(np.linalg.norm(point - line[0]))
    start, end = line[:-1], line[1:]
    vectors = end - start
    lengths = np.einsum("ij,ij->i", vectors, vectors)
    relative = point - start
    t = np.divide(
        np.einsum("ij,ij->i", relative, vectors),
        lengths,
        out=np.zeros(len(start)),
        where=lengths > 0,
    )
    closest = start + np.clip(t, 0.0, 1.0)[:, None] * vectors
    return float(np.min(np.linalg.norm(closest - point, axis=1)))


def _tangent(line, endpoint):
    samples = line if endpoint == 0 else line[::-1]
    d = np.linalg.norm(samples[1:] - samples[0], axis=1)
    eligible = np.flatnonzero(d >= 5.0)
    if not len(d) or d.max() == 0:
        return None
    idx = int(eligible[0]) + 1 if len(eligible) else int(np.argmax(d)) + 1
    outward = samples[0] - samples[idx]
    return outward / np.linalg.norm(outward)


def _bracketing_gap(first, second, point, max_distance):
    endpoints = []
    for line in (first, second):
        i = (
            0
            if np.linalg.norm(line[0] - point) < np.linalg.norm(line[-1] - point)
            else -1
        )
        p = line[i]
        tangent = _tangent(line, i)
        if tangent is None or np.linalg.norm(p - point) > max_distance:
            return False
        endpoints.append((p, tangent))
    (p, t1), (q, t2) = endpoints
    gap = q - p
    length = float(np.linalg.norm(gap))
    if length <= 2 or length > 2 * max_distance:
        return False
    direction = gap / length
    if np.dot(t1, direction) < 0.85 or np.dot(t2, -direction) < 0.85:
        return False
    fraction = float(np.dot(point - p, direction) / length)
    perpendicular = float(np.linalg.norm(point - (p + fraction * gap)))
    return 0.18 < fraction < 0.82 and perpendicular <= min(8.0, 0.15 * length)


def assign_labels(
    polylines: Iterable,
    anchors: Iterable[LabelAnchor],
    *,
    max_distance: float = 30.0,
    ambiguity_margin: float = 3.0,
) -> list[LabelAssignment]:
    """Unambiguous nearest segment association, manual priority, no imputation.
    OCR interrupted fragments may share labels only if terminal tangents bracket
    the label; detached OCR requires a plausible tangent continuation."""
    if not math.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("max_distance must be positive and finite")
    if not math.isfinite(ambiguity_margin) or ambiguity_margin < 0:
        raise ValueError("ambiguity_margin must be nonnegative and finite")
    lines = [np.asarray(line, dtype=float) for line in polylines]
    for line in lines:
        if (
            line.ndim != 2
            or line.shape[1] != 2
            or not len(line)
            or not np.isfinite(line).all()
        ):
            raise ValueError(
                "polylines must be finite, non-empty Nx2 x,y coordinate arrays"
            )
    if not lines:
        return []
    boxes = np.array([(line.min(axis=0), line.max(axis=0)) for line in lines])
    assignments = [[] for _ in lines]
    for anchor in anchors:
        # This source is explicitly review-only. A manually confirmed value
        # must come back as source="manual"; do not trust proximity/confidence.
        if str(anchor.source).strip().lower() in _PROVISIONAL_SOURCES:
            continue
        point = np.array((anchor.x, anchor.y))
        bbox = np.flatnonzero(
            np.all(
                (point >= boxes[:, 0] - max_distance)
                & (point <= boxes[:, 1] + max_distance),
                axis=1,
            )
        )
        candidates = [
            (d, i)
            for d, i in sorted(
                (_polyline_distance(lines[int(i)], point), int(i)) for i in bbox
            )
            if d <= max_distance
        ]
        if not candidates:
            continue
        d0, i0 = candidates[0]
        gap_pair = None
        if anchor.source == "ocr":
            for d1, i1 in candidates[1:]:
                if _bracketing_gap(lines[i0], lines[i1], point, max_distance):
                    if gap_pair is not None:
                        gap_pair = None
                        break
                    gap_pair = (d1, i1)
        ambiguous = len(candidates) > 1 and candidates[1][0] - d0 <= ambiguity_margin
        if gap_pair is not None:
            d1, i1 = gap_pair
            third = [(d, i) for d, i in candidates if i not in (i0, i1)]
            if third and third[0][0] <= max(d0, d1) + ambiguity_margin:
                continue
            targets = [(d0, i0, "aligned label gap"), (d1, i1, "aligned label gap")]
        elif ambiguous:
            continue
        else:
            if anchor.source == "ocr" and d0 > min(8.0, max_distance * 0.3):
                aligned = False
                for endpoint in (0, -1):
                    end = lines[i0][endpoint]
                    vec = point - end
                    gap = float(np.linalg.norm(vec))
                    tangent = _tangent(lines[i0], endpoint)
                    if (
                        0 < gap <= max_distance
                        and tangent is not None
                        and np.dot(vec / gap, tangent) >= 0.90
                    ):
                        aligned = True
                        break
                if not aligned:
                    continue
            targets = [(d0, i0, "nearest unambiguous contour")]
        for d, i, reason in targets:
            confidence = anchor.confidence * (1.0 - 0.35 * min(1.0, d / max_distance))
            assignments[i].append((anchor, confidence, reason))
    results = []
    for records in assignments:
        if not records:
            results.append(
                LabelAssignment(None, 0.0, "unassigned", "no unambiguous label")
            )
            continue
        manual = [r for r in records if r[0].source == "manual"]
        preferred = manual or records
        best, confidence, reason = max(preferred, key=lambda r: r[1])
        if not all(
            math.isclose(r[0].value, best.value, abs_tol=1e-7) for r in preferred
        ):
            results.append(
                LabelAssignment(None, 0.0, "unassigned", "conflicting labels")
            )
        else:
            results.append(
                LabelAssignment(best.value, float(confidence), best.source, reason)
            )
    return results
