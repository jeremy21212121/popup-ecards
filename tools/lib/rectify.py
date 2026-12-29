"""Perspective rectification with PIL + numpy (no OpenCV)."""
import numpy as np
from PIL import Image

# The source photos are 36 MP; allow PIL to open them.
Image.MAX_IMAGE_PIXELS = None


def perspective_coeffs(dst_pts, src_pts) -> tuple:
    """Coefficients for PIL's PERSPECTIVE transform mapping OUTPUT px -> INPUT px."""
    rows, rhs = [], []
    for (X, Y), (x, y) in zip(dst_pts, src_pts):
        rows.append([X, Y, 1, 0, 0, 0, -x * X, -x * Y])
        rows.append([0, 0, 0, X, Y, 1, -y * X, -y * Y])
        rhs += [x, y]
    sol = np.linalg.lstsq(np.array(rows, float), np.array(rhs, float), rcond=None)[0]
    return tuple(float(v) for v in sol)


def warp_quad(img: Image.Image, src_quad, out_size, resample=Image.Resampling.BICUBIC) -> Image.Image:
    """Map the source quadrilateral (TL, TR, BR, BL in photo px) onto a W x H rectangle.

    PIL's warp does not prefilter, so render larger than needed and downscale
    with LANCZOS afterwards when the output is smaller than the source region.
    """
    w, h = out_size
    dst = [(0, 0), (w, 0), (w, h), (0, h)]
    return img.transform((w, h), Image.Transform.PERSPECTIVE, perspective_coeffs(dst, src_quad), resample)


def apply_homography(coeffs, pts) -> np.ndarray:
    """Apply PIL-style coefficients to points (N, 2): output px -> input px."""
    a, b, c, d, e, f, g, h = coeffs
    pts = np.asarray(pts, float)
    den = g * pts[:, 0] + h * pts[:, 1] + 1.0
    return np.stack(
        [(a * pts[:, 0] + b * pts[:, 1] + c) / den, (d * pts[:, 0] + e * pts[:, 1] + f) / den], axis=1
    )


def fit_line(points, iterations: int = 2, reject_sigma: float = 2.5):
    """Total-least-squares line through points (N, 2) with outlier rejection.

    Returns (point_on_line, unit_direction).
    """
    pts = np.asarray(points, float)
    keep = np.ones(len(pts), bool)
    centre, direction = pts.mean(axis=0), np.array([1.0, 0.0])
    for _ in range(iterations + 1):
        sel = pts[keep]
        centre = sel.mean(axis=0)
        _, _, vt = np.linalg.svd(sel - centre)
        direction = vt[0]
        normal = np.array([-direction[1], direction[0]])
        dist = (pts - centre) @ normal
        sigma = max(1e-6, float(np.std(dist[keep])))
        keep = np.abs(dist) < reject_sigma * sigma
        if keep.sum() < 2:
            break
    return centre, direction


def intersect(line_a, line_b) -> tuple:
    """Intersection of two (point, direction) lines."""
    (p, d), (q, e) = line_a, line_b
    t = np.linalg.solve(np.array([d, -np.asarray(e)]).T, np.asarray(q) - np.asarray(p))
    pt = np.asarray(p) + t[0] * np.asarray(d)
    return float(pt[0]), float(pt[1])
