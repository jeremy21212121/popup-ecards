"""Saving textures, manifest fragments, and checks on slice art."""
import json
import math

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .paths import ASSETS, MANIFEST_D, SLICES, ensure_dirs


def bleed_rgb(rgba: np.ndarray, threshold: int = 8) -> np.ndarray:
    """Copy the nearest visible colour under transparent pixels.

    Without this, texture filtering and mipmaps pull the (arbitrary) colour of
    fully transparent texels into cut-out edges as dark or light fringes.
    """
    opaque = rgba[..., 3] > threshold
    if not opaque.any():
        return rgba
    _, (iy, ix) = ndi.distance_transform_edt(~opaque, return_indices=True)
    out = rgba.copy()
    out[..., :3] = rgba[iy, ix, :3]
    return out


PROFILE_STEP_MM = 0.5


def paper_extent(rgba: np.ndarray, px_per_mm: float, anchor_px) -> dict:
    """Where the paper actually is, in slice millimetres.

    Returns the tight bounds of the opaque pixels and `floor`: the lowest
    paper in each PROFILE_STEP_MM-wide column of s (None where the column is
    empty). tools/check_kinematics.mjs uses the floor to prove that nothing
    is pressed into a page when the card closes.
    """
    ys, xs = np.nonzero(rgba[..., 3] >= 128)
    if not len(xs):
        raise ValueError("slice has no opaque pixels")
    s = (xs + 0.5 - anchor_px[0]) / px_per_mm
    low = (anchor_px[1] - (ys + 1)) / px_per_mm       # bottom edge of each pixel
    s0 = math.floor(s.min() / PROFILE_STEP_MM) * PROFILE_STEP_MM
    bins = np.floor((s - s0) / PROFILE_STEP_MM).astype(int)
    floor = np.full(bins.max() + 1, np.inf)
    np.minimum.at(floor, bins, low)
    return {
        "sMin": round(float(s.min() - 0.5 / px_per_mm), 3),
        "sMax": round(float(s.max() + 0.5 / px_per_mm), 3),
        "hMin": round(float(low.min()), 3),
        "hMax": round(float((anchor_px[1] - ys.min()) / px_per_mm), 3),
        "floor": {
            "s0": s0,
            "step": PROFILE_STEP_MM,
            "h": [None if math.isinf(v) else round(float(v), 2) for v in floor],
        },
    }


def save_slice(name: str, rgba: np.ndarray, px_per_mm: float, anchor_px) -> dict:
    """Write assets/slices/<name>.webp (lossless) and its manifest fragment.

    px_per_mm is the size the slice has on the card, so passing a smaller
    value than the art was drawn at prints it larger.
    """
    ensure_dirs()
    rgba = bleed_rgb(np.ascontiguousarray(rgba))
    path = SLICES / f"{name}.webp"
    Image.fromarray(rgba, mode="RGBA").save(path, format="WEBP", lossless=True, exact=True, method=6)
    h, w = rgba.shape[:2]
    fragment = {
        "file": f"slices/{name}.webp",
        "px": [w, h],
        "pxPerMm": round(float(px_per_mm), 5),
        "anchorPx": [round(float(anchor_px[0]), 3), round(float(anchor_px[1]), 3)],
        "paper": paper_extent(rgba, px_per_mm, anchor_px),
    }
    (MANIFEST_D / f"{name}.json").write_text(json.dumps(fragment))
    return fragment


def save_flat(name: str, rgb: np.ndarray, size_mm, quality: int = 86) -> dict:
    """Write assets/<name>.webp (opaque, lossy) and its manifest fragment."""
    ensure_dirs()
    img = Image.fromarray(np.ascontiguousarray(rgb[..., :3]), mode="RGB")
    path = ASSETS / f"{name}.webp"
    img.save(path, format="WEBP", quality=quality, method=6)
    fragment = {"file": f"{name}.webp", "px": [img.width, img.height], "mm": list(size_mm)}
    (MANIFEST_D / f"{name}.json").write_text(json.dumps(fragment, indent=2))
    return fragment


def lint_chamfer(rgba: np.ndarray, px_per_mm: float, anchor_px, m: float, tol_mm: float = 0.45) -> list:
    """Art past an attachment corner must be empty below h = (|s| - m) / sqrt(2).

    Returns a list of human-readable violations (empty when the slice is fine).
    Applies to both ends, so a slice that passes can be used on any fence side.
    """
    h_px, w_px = rgba.shape[:2]
    ys, xs = np.nonzero(rgba[..., 3] >= 128)
    s = (xs - anchor_px[0]) / px_per_mm
    h = (anchor_px[1] - ys) / px_per_mm
    need = (np.abs(s) - m) / math.sqrt(2.0)
    bad = (np.abs(s) > m) & (h < need - tol_mm)
    if not bad.any():
        return []
    out = []
    for side, mask in (("left", bad & (s < 0)), ("right", bad & (s > 0))):
        if mask.any():
            worst = float((need - h)[mask].max())
            out.append(
                f"{side} end: {int(mask.sum())} px below the chamfer line "
                f"(worst {worst:.2f} mm, at s={float(s[mask][np.argmax((need - h)[mask])]):.1f} mm)"
            )
    return out


def lint_thin_features(rgba: np.ndarray, px_per_mm: float, min_mm: float = 0.7) -> dict:
    """Estimate how much of the art (and of its gaps) is thinner than min_mm.

    Thin paper disappears or shimmers at a distance; thin gaps close up.
    """
    solid = rgba[..., 3] >= 128
    r = max(1, int(round(min_mm * px_per_mm / 2)))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    disk = xx * xx + yy * yy <= r * r
    opened = ndi.binary_opening(solid, structure=disk)
    closed = ndi.binary_closing(solid, structure=disk)
    area = max(1, int(solid.sum()))
    return {
        "thin_paper_pct": round(100.0 * float((solid & ~opened).sum()) / area, 2),
        "thin_gap_pct": round(100.0 * float((closed & ~solid).sum()) / area, 2),
    }


def preview(rgba: np.ndarray, path, bg=(46, 52, 48), scale: float = 1.0, grid_mm=None, px_per_mm=None,
            anchor_px=None) -> None:
    """Flatten RGBA onto a plain background for viewing. Optional mm grid from the anchor."""
    f = rgba.astype(np.float32)
    a = f[..., 3:4] / 255.0
    out = f[..., :3] * a + np.array(bg, np.float32) * (1 - a)
    img = Image.fromarray(out.round().astype(np.uint8), mode="RGB")
    if grid_mm and px_per_mm and anchor_px is not None:
        from PIL import ImageDraw

        draw = ImageDraw.Draw(img)
        step = grid_mm * px_per_mm
        x = anchor_px[0] % step
        while x < img.width:
            draw.line([(x, 0), (x, img.height)], fill=(90, 96, 92), width=1)
            x += step
        y = anchor_px[1] % step
        while y < img.height:
            draw.line([(0, y), (img.width, y)], fill=(90, 96, 92), width=1)
            y += step
        draw.line([(anchor_px[0], 0), (anchor_px[0], img.height)], fill=(200, 200, 120), width=1)
        draw.line([(0, anchor_px[1]), (img.width, anchor_px[1])], fill=(200, 200, 120), width=1)
    if scale != 1.0:
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.Resampling.LANCZOS)
    img.save(path)
