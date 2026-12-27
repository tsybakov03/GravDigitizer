"""Conservative georeference transfer between two images of the same map.

Only a caller-provided raster with an existing non-approximate map transform
and explicit CRS is a valid counterpart. Accepted affines are relative fits
and inherit the counterpart's absolute georeferencing accuracy. No contour
vectors or guessed map nomenclature are used.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from affine import Affine
from rasterio.crs import CRS
from rasterio.errors import RasterioError
from rasterio.warp import transform as transform_crs


class RegistrationError(ValueError):
    """No defensible, unambiguous registration could be established."""


class _Raster(Protocol):
    path: Path
    image: np.ndarray

    @property
    def transform(self) -> Affine | None: ...
    @property
    def crs(self) -> CRS | None: ...
    @property
    def status(self) -> str: ...
    @property
    def approximate(self) -> bool: ...


@dataclass(frozen=True)
class RegistrationResult:
    """Relative image-registration evidence and source-to-map affine.

    Transform maps source pixel corners to world coordinates, independently
    of the smaller matching-resolution images used internally. No source pixels
    are warped. Errors measure alignment in the supplied reference image's
    pixels and are not absolute geodetic accuracies.
    """

    transform: Affine
    crs: CRS
    reference_path: Path
    source_path: Path
    inliers: int
    matches: int
    inlier_ratio: float
    rmse_px: float
    p95_px: float
    coverage: float
    edge_agreement: float
    source: str
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Features:
    gray: np.ndarray
    keypoints: tuple
    descriptors: np.ndarray
    sx: float
    sy: float


def _prepare(image: np.ndarray, max_dimension: int) -> _Features:
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise RegistrationError("Expected a grayscale or RGB source image")
    if gray.dtype != np.uint8:
        raise RegistrationError("Registration requires normalized uint8 rasters")
    height, width = gray.shape
    if min(height, width) < 64:
        raise RegistrationError("Raster is too small for reliable registration")
    scale = min(1.0, max_dimension / max(height, width))
    if scale < 1:
        gray = cv2.resize(
            gray, (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    sx, sy = gray.shape[1] / width, gray.shape[0] / height
    # SIFT tolerates moderate scan rotation and scale changes. Low contrast
    # threshold retains faded map labels and line junctions.
    sift = cv2.SIFT_create(nfeatures=6500, contrastThreshold=0.015)
    kp, desc = sift.detectAndCompute(gray, None)
    if desc is None or len(kp) < 30:
        raise RegistrationError("Not enough distinct image features")
    return _Features(gray, kp, desc, sx, sy)


def _matches(aa: _Features, bb: _Features, ratio: float):
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    fwd = matcher.knnMatch(aa.descriptors, bb.descriptors, k=2)
    rev = matcher.knnMatch(bb.descriptors, aa.descriptors, k=2)
    reverse = {
        pair[0].queryIdx: pair[0].trainIdx for pair in rev
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
    }
    mutual = [
        pair[0] for pair in fwd
        if len(pair) == 2
        and pair[0].distance < ratio * pair[1].distance
        and reverse.get(pair[0].trainIdx) == pair[0].queryIdx
    ]
    # SIFT may create multiple orientation descriptors at the same location.
    used_a, used_b, unique = set(), set(), []
    for m in sorted(mutual, key=lambda match: match.distance):
        akey = tuple(round(v, 1) for v in aa.keypoints[m.queryIdx].pt)
        bkey = tuple(round(v, 1) for v in bb.keypoints[m.trainIdx].pt)
        if akey in used_a or bkey in used_b:
            continue
        used_a.add(akey)
        used_b.add(bkey)
        unique.append(m)
    x = np.asarray([aa.keypoints[m.queryIdx].pt for m in unique], dtype=np.float64)
    y = np.asarray([bb.keypoints[m.trainIdx].pt for m in unique], dtype=np.float64)
    return x, y


def _coverage(points: np.ndarray, shape: tuple[int, int]):
    h, w = shape
    area = cv2.contourArea(cv2.convexHull(points.astype(np.float32)))
    return area / (h * w), np.ptp(points, axis=0) / np.array([w, h])


def _edge_agreement(src: np.ndarray, ref: np.ndarray, matrix: np.ndarray) -> float:
    """Independent content check on interior source edges, not blank paper."""
    src_edges = cv2.Canny(src, 45, 110)
    ref_edges = cv2.Canny(ref, 45, 110)
    h, w = src.shape
    y0, y1 = round(0.13 * h), round(0.80 * h)
    x0, x1 = round(0.13 * w), round(0.87 * w)
    rows, cols = np.nonzero(src_edges[y0:y1, x0:x1])
    if len(rows) < 100:
        return 0.0
    stride = max(1, len(rows) // 50000)
    xy = np.column_stack((cols[::stride] + x0, rows[::stride] + y0))
    dst = xy @ matrix[:, :2].T + matrix[:, 2]
    dx, dy = np.rint(dst[:, 0]).astype(int), np.rint(dst[:, 1]).astype(int)
    valid = (dx >= 0) & (dy >= 0) & (dx < ref.shape[1]) & (dy < ref.shape[0])
    if np.mean(valid) < 0.80:
        return 0.0
    distance = cv2.distanceTransform(
        (ref_edges == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_3
    )
    good = np.count_nonzero(distance[dy[valid], dx[valid]] <= 3.0)
    return float(good / len(xy))


def _reference_check(reference: _Raster) -> None:
    if (
        reference.transform is None
        or reference.crs is None
        or reference.status != "georeferenced"
        or reference.approximate
    ):
        raise RegistrationError(
            "Counterpart must have an explicit CRS and non-approximate georeference"
        )


def _register(
    source: _Raster, reference: _Raster, src: _Features, *,
    max_dimension: int, ratio: float, min_inliers: int,
    min_inlier_ratio: float, min_coverage: float, max_rmse: float,
    min_edge_agreement: float,
) -> RegistrationResult:
    _reference_check(reference)
    assert reference.transform is not None and reference.crs is not None
    if Path(source.path).resolve() == Path(reference.path).resolve():
        raise RegistrationError("Source and counterpart must be distinct raster files")
    ref = _prepare(reference.image, max_dimension)
    xx, yy = _matches(src, ref, ratio)
    if len(xx) < min_inliers:
        raise RegistrationError(f"Only {len(xx)} unique feature correspondences")
    # Reject incompatible nonlinear residuals instead of silently extrapolating.
    matrix, mask = cv2.estimateAffine2D(
        xx, yy, method=cv2.RANSAC, ransacReprojThreshold=3.0,
        maxIters=10000, confidence=0.999, refineIters=20,
    )
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        raise RegistrationError("Cannot fit a stable affine to image matches")
    mask = mask.ravel().astype(bool)
    n = int(mask.sum())
    fraction = n / len(mask)
    if n < min_inliers or fraction < min_inlier_ratio:
        raise RegistrationError(
            f"Insufficient inliers ({n}/{len(mask)}, {fraction:.0%})"
        )
    src_cov, src_spread = _coverage(xx[mask], src.gray.shape)
    ref_cov, ref_spread = _coverage(yy[mask], ref.gray.shape)
    coverage = min(src_cov, ref_cov)
    if (
        coverage < min_coverage
        or np.min(src_spread) < 0.45
        or np.min(ref_spread) < 0.45
    ):
        raise RegistrationError("Feature inliers do not adequately span both images")
    central = (
        (xx[mask, 0] > src.gray.shape[1] * 0.15)
        & (xx[mask, 0] < src.gray.shape[1] * 0.85)
        & (xx[mask, 1] > src.gray.shape[0] * 0.15)
        & (xx[mask, 1] < src.gray.shape[0] * 0.80)
    )
    if int(central.sum()) < max(12, int(n * 0.12)):
        raise RegistrationError("Insufficient independent inlier matches in map interior")
    linear = matrix[:, :2]
    sv = np.linalg.svd(linear, compute_uv=False)
    if (
        np.linalg.det(linear) <= 0 or sv.min() < 0.1
        or sv.max() > 10 or sv.max() / sv.min() > 2.5
    ):
        raise RegistrationError("Implausible image-to-image affine")
    delta = xx[mask] @ linear.T + matrix[:, 2] - yy[mask]
    dist = np.linalg.norm(delta, axis=1)
    rmse_match = float(np.sqrt(np.mean(dist ** 2)))
    if rmse_match > max_rmse or float(np.quantile(dist, 0.95)) > 2.5:
        raise RegistrationError(
            f"Affine residual too large ({rmse_match:.2f} matching pixels)"
        )
    agreement = _edge_agreement(src.gray, ref.gray, matrix)
    if agreement < min_edge_agreement:
        raise RegistrationError(f"Map interior edge agreement too low ({agreement:.0%})")
    # OpenCV keypoints are pixel centres; rasterio Affine inputs are corners.
    # Convert to corner coordinates before restoring original image dimensions.
    match_affine = Affine(
        matrix[0, 0], matrix[0, 1], matrix[0, 2],
        matrix[1, 0], matrix[1, 1], matrix[1, 2],
    )
    source_to_reference = (
        Affine.scale(1 / ref.sx, 1 / ref.sy)
        * Affine.translation(0.5, 0.5)
        * match_affine
        * Affine.translation(-0.5, -0.5)
        * Affine.scale(src.sx, src.sy)
    )
    transform = reference.transform * source_to_reference
    dist_px = np.linalg.norm(delta / np.array([ref.sx, ref.sy]), axis=1)
    return RegistrationResult(
        transform=transform, crs=reference.crs,
        reference_path=Path(reference.path), source_path=Path(source.path),
        inliers=n, matches=len(mask), inlier_ratio=fraction,
        rmse_px=float(np.sqrt(np.mean(dist_px ** 2))),
        p95_px=float(np.quantile(dist_px, 0.95)), coverage=float(coverage),
        edge_agreement=agreement,
        source=f"image_registration:{Path(reference.path).name}",
        warnings=(
            ("Affine georeference transferred from a matching raster; "
             "residual measures relative image alignment, not absolute map accuracy."),
        ),
    )


def _check_settings(max_dimension, ratio, min_inliers, min_inlier_ratio,
                    min_coverage, max_rmse, min_edge_agreement):
    if max_dimension < 128 or min_inliers < 12:
        raise ValueError("max_dimension must be >=128 and min_inliers >=12")
    if not (0 < ratio < 1 and 0 < min_inlier_ratio <= 1
            and 0 < min_coverage <= 1 and 0 < min_edge_agreement <= 1
            and max_rmse > 0):
        raise ValueError("Registration thresholds must be positive valid fractions/residual")


def register_raster(
    source: _Raster, reference: _Raster, *,
    max_dimension: int = 2000, ratio: float = 0.75,
    min_inliers: int = 30, min_inlier_ratio: float = 0.60,
    min_coverage: float = 0.20, max_rmse: float = 1.5,
    min_edge_agreement: float = 0.55,
) -> RegistrationResult:
    """Transfer a verified counterpart's georeference to the source pixel grid.

    Refuses feature-poor, mutually inconsistent, clustered or poorly aligned
    correspondence sets. Residual thresholds are at the matching resolution.
    Default settings are deliberately conservative for historical maps.
    """
    _check_settings(max_dimension, ratio, min_inliers, min_inlier_ratio,
                    min_coverage, max_rmse, min_edge_agreement)
    _reference_check(reference)
    src = _prepare(source.image, max_dimension)
    return _register(
        source, reference, src, max_dimension=max_dimension, ratio=ratio,
        min_inliers=min_inliers, min_inlier_ratio=min_inlier_ratio,
        min_coverage=min_coverage, max_rmse=max_rmse,
        min_edge_agreement=min_edge_agreement,
    )


def _equivalent(
    a: RegistrationResult, b: RegistrationResult, shape: tuple[int, int],
    tolerance_pixels: float,
) -> bool:
    """Compare two geographic transforms in the same source-pixel space."""
    h, w = shape
    points = [(0, 0), (w, 0), (0, h), (w, h), (w / 2, h / 2)]
    world = [b.transform * p for p in points]
    if b.crs != a.crs:
        try:
            x, y = transform_crs(
                b.crs, a.crs, [p[0] for p in world], [p[1] for p in world]
            )
            world = list(zip(x, y, strict=True))
        except (RasterioError, ValueError):
            return False
    pixels = np.asarray([(~a.transform) * p for p in world])
    delta = np.linalg.norm(pixels - np.asarray(points), axis=1)
    return bool(np.isfinite(delta).all() and np.max(delta) <= tolerance_pixels)


def register_from_candidates(
    source: _Raster, references: Iterable[_Raster], *,
    equivalent_tolerance_px: float = 5.0, max_dimension: int = 2000,
    ratio: float = 0.75, min_inliers: int = 30,
    min_inlier_ratio: float = 0.60, min_coverage: float = 0.20,
    max_rmse: float = 1.5, min_edge_agreement: float = 0.55,
) -> RegistrationResult:
    """Find a unique credible counterpart; reject conflicting viable matches.

    References may be a generator to avoid keeping all large rasters in memory.
    Unreferenced or approximate candidates are ignored. Equivalent world
    transforms within the stated source pixel tolerance are reconciled.
    Distinct viable locations are an ambiguity, not a basis for ranking.
    """
    _check_settings(max_dimension, ratio, min_inliers, min_inlier_ratio,
                    min_coverage, max_rmse, min_edge_agreement)
    if equivalent_tolerance_px <= 0:
        raise ValueError("equivalent_tolerance_px must be positive")
    src = _prepare(source.image, max_dimension)
    accepted = []
    failures = []
    for reference in references:
        try:
            result = _register(
                source, reference, src, max_dimension=max_dimension,
                ratio=ratio, min_inliers=min_inliers,
                min_inlier_ratio=min_inlier_ratio, min_coverage=min_coverage,
                max_rmse=max_rmse, min_edge_agreement=min_edge_agreement,
            )
        except RegistrationError as exc:
            failures.append(f"{Path(reference.path).name}: {exc}")
            continue
        if any(
            not _equivalent(result, prior, source.image.shape[:2], equivalent_tolerance_px)
            for prior in accepted
        ):
            raise RegistrationError(
                "Ambiguous counterpart registration: conflicting georeferences from "
                + ", ".join(p.reference_path.name for p in accepted + [result])
            )
        accepted.append(result)
    if not accepted:
        examples = "; ".join(failures[:3])
        raise RegistrationError(
            "No verified matching raster found" + (f" ({examples})" if examples else "")
        )
    return max(accepted, key=lambda r: (r.edge_agreement, r.inliers, -r.rmse_px))
