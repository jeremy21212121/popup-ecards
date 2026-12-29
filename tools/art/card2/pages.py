"""Inside pages: card2/assets/page_left.webp and page_right.webp.

The two pages as flat, evenly lit prints with the real handwriting, out to the card's cut
edge, with the fold on the right of page_left and on the left of page_right.

Two photos show the open card: `front` from its bottom edge and `back` from its top edge.
In each the pop-up hides the part of both pages behind it and fingers hold an edge, and each
is sharp near the camera and soft at the far end. A page is therefore put together from both:

1. geometry: the pages are separate planes, so each (photo, page) gets its own homography,
   fitted to the four edges of the printed cream panel (which are found where cream turns to
   the white margin). What is left of the paper's bend is taken out along the edges.
2. registration: the second view of a page is matched to the first block by block and
   re-sampled from its photo with a smooth displacement field, so that the two agree to a
   fraction of a pixel where they are blended.
3. lighting: each view is divided by the colour of its bare paper, estimated around the print
   and the handwriting, which removes the lighting gradient and the light and shadow thrown
   through the pop-up.
4. masks: hand-drawn polygons (BAD) mark what is not page in each view.
5. compose: the view that shows the handwriting best leads (left page: front, right page:
   back), the other fills its gaps and leads at the far end, bare paper with a little grain
   fills what neither shows, and the white margin is redrawn.

Not recoverable from any photo, and left as bare paper: the part of each page behind the
pop-up next to the fold and the paper under the envelope seal on the right page's outer edge.
The third photo (half closed) shows nothing the two do not.

One pen stroke is not in any photo either: the top of the E of MERRY on the right page
(under a finger tip in one photo, behind the pop-up in the other). Without it the word
reads "MtRRY", so RESTORED_STROKES redraws just that - the top of the stem and the top
bar - in the ink colour of the letter's own stem. It is the only handwriting on either
page that is not photographed; empty RESTORED_STROKES to leave the letter as found.

PAGES_DEBUG=<dir> writes the rectified and the flat-fielded views there as JPEGs.
"""
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from lib import rectify
from lib.alpha import save_flat
from lib.paths import PHOTO2_OPEN_BACK, PHOTO2_OPEN_FRONT

PAGE_MM = (127.0, 178.0)
OUT_PX = (1536, 2152)               # 12.09 px per mm
K = OUT_PX[0] / PAGE_MM[0]
SIDES = ("left", "right")
PHOTOS = {"front": PHOTO2_OPEN_FRONT, "back": PHOTO2_OPEN_BACK}

# White margin round each page's printed panel (mm). Measured on the rectified photos, from the
# card's cut edge to the panel, where the edge lies on a dark background near the camera.
INSET = {
    "left": {"outer": 2.1, "top": 2.8, "bottom": 2.9, "fold": 1.35},
    "right": {"outer": 2.3, "top": 2.8, "bottom": 2.9, "fold": 1.35},
}
BLEED_MM = 0.2                      # the photographed panel is fitted this much larger than the panel that
                                    # is drawn, so that no sliver of photographed margin shows inside it

# Hand-located outer corners of each page in photo pixels, in page order (TL, TR, BR, BL),
# good to about 50 px. They only seed the edge search.
COARSE_QUAD = {
    ("front", "left"): [(1921, 1341), (4203, 1424), (4052, 4470), (300, 4280)],
    ("front", "right"): [(4203, 1424), (6534, 1508), (7808, 4490), (4052, 4470)],
    ("back", "right"): [(4205, 4350), (460, 4480), (1609, 1598), (3849, 1548)],
    ("back", "left"): [(7567, 4105), (4205, 4350), (3849, 1548), (5987, 1498)],
}
# Stretches of the fold-side edge (fractions from the card's top end) that the pop-up leaves
# in view. The other edges need none: fingers and the sticker are thrown out as outliers.
FOLD_SPAN = {"front": (0.74, 0.99), "back": (0.01, 0.30)}


def print_rect(side: str) -> tuple:
    """Printed panel (x0, y0, x1, y1) in page mm."""
    i = INSET[side]
    left, right = (i["outer"], i["fold"]) if side == "left" else (i["fold"], i["outer"])
    return left, i["top"], PAGE_MM[0] - right, PAGE_MM[1] - i["bottom"]


# --- 1. geometry -------------------------------------------------------------------------

def edge_ends(quad, side: str) -> dict:
    """End points of the four edges of a page quad (TL, TR, BR, BL), by name."""
    tl, tr, br, bl = (np.asarray(p, float) for p in quad)
    left, right = (tl, bl), (tr, br)
    outer, fold = (left, right) if side == "left" else (right, left)
    return {"top": (tl, tr), "bottom": (bl, br), "outer": outer, "fold": fold}


def profile_strip(photo: np.ndarray, p0, p1, centre, reach: int, n: int):
    """Photo resampled along the edge p0 -> p1: rows run from inside the page (first) to outside.

    Returns (strip float32 (2 * reach + 1, n, 3), the n points on the edge, the outward unit normal).
    """
    along = (p1 - p0) / np.hypot(*(p1 - p0))
    across = np.array([-along[1], along[0]])
    if across @ (centre - (p0 + p1) / 2) > 0:
        across = -across
    base = p0 + np.linspace(0.0, 1.0, n)[:, None] * (p1 - p0)
    xy = base[None] + np.arange(-reach, reach + 1)[:, None, None] * across
    strip = np.stack([ndi.map_coordinates(photo[..., c], [xy[..., 1], xy[..., 0]], order=1, mode="nearest")
                      for c in range(3)], axis=-1).astype(np.float32)
    return strip, base, across


def panel_edge(strip: np.ndarray) -> np.ndarray:
    """Row (sub-pixel, NaN where none) at which each column of a strip leaves the printed panel.

    The panel's paper is cream (red well above blue) and the margin is neutral white, so
    the edge is where the relative chroma (R - B) / R falls half way from the panel's
    level to that of the first stretch of margin. Columns are averaged with their
    neighbours first.
    """
    s = ndi.uniform_filter1d(ndi.gaussian_filter1d(strip, 1.5, axis=0), 7, axis=1)
    r, g, b = s[..., 0], s[..., 1], s[..., 2]
    chroma = (r - b) / np.maximum(r, 40.0)
    white = ((chroma > -0.04) & (chroma < 0.045) & (np.abs(g - r) < 0.04 * r)
             & (r > 0.6 * np.percentile(r, 90, axis=0)))
    rows, cols = chroma.shape
    run = 8                                                 # the margin must be this many rows of white
    solid = ndi.minimum_filter1d(white.astype(np.uint8), run, axis=0, origin=-(run // 2)) > 0
    out = np.full(cols, np.nan, np.float32)
    for j in range(cols):
        for i in np.nonzero(solid[:, j])[0]:
            if i < 30:
                continue
            end = i
            while end < min(rows, i + 30) and white[end, j]:
                end += 1
            margin = float(np.median(chroma[i + 2:end, j]))
            panel = float(np.median(chroma[i - 30:i - 10, j]))
            if panel - margin < 0.03:
                break                                       # white, but not preceded by cream
            level = 0.5 * (panel + margin)
            k = min(i + 4, rows - 2)
            while k > 1 and chroma[k, j] < level:
                k -= 1
            step = chroma[k, j] - chroma[k + 1, j]
            out[j] = k + (chroma[k, j] - level) / step if step > 1e-6 else k
            break
    return out


def robust_line(points: np.ndarray, tolerance: float = 2.0, trials: int = 300, seed: int = 1):
    """RANSAC line through points (N, 2), refined by least squares on its inliers."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(trials):
        a, b = points[rng.choice(len(points), 2, replace=False)]
        d = b - a
        length = np.hypot(*d)
        if length < 50:
            continue
        normal = np.array([-d[1], d[0]]) / length
        inliers = np.abs((points - a) @ normal) < tolerance
        if best is None or inliers.sum() > best.sum():
            best = inliers
    return rectify.fit_line(points[best]), best


def photo_rect(side: str) -> tuple:
    """Where the photographed panel's edges are put (x0, y0, x1, y1; page mm)."""
    x0, y0, x1, y1 = print_rect(side)
    return x0 - BLEED_MM, y0 - BLEED_MM, x1 + BLEED_MM, y1 + BLEED_MM


def panel_corners(side: str) -> list:
    x0, y0, x1, y1 = photo_rect(side)
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def detect_edges(photo: np.ndarray, quad, tag: str, side: str, reach: int, n: int = 900) -> dict:
    """Points found on each edge of the printed panel, searched for around `quad` (photo px)."""
    centre = np.mean(quad, axis=0)
    found = {}
    for name, (p0, p1) in edge_ends(quad, side).items():
        strip, base, across = profile_strip(photo, p0, p1, centre, reach, n)
        row = panel_edge(strip)
        ok = ~np.isnan(row)
        if name == "fold":
            t = np.linspace(0.0, 1.0, n)
            ok &= (t >= FOLD_SPAN[tag][0]) & (t <= FOLD_SPAN[tag][1])
        found[name] = base[ok] + (row[ok, None] - reach) * across
    return found


def fit_panel_quad(photo: np.ndarray, tag: str, side: str) -> np.ndarray:
    """Corners (TL, TR, BR, BL; photo px) of a page's printed panel, from four fitted edge lines."""
    w, h = PAGE_MM
    seed = rectify.perspective_coeffs([(0, 0), (w, 0), (w, h), (0, h)], COARSE_QUAD[(tag, side)])
    quad = rectify.apply_homography(seed, panel_corners(side))
    left, right = ("outer", "fold") if side == "left" else ("fold", "outer")
    for reach in (70, 40):
        line = {name: robust_line(pts)[0] for name, pts in detect_edges(photo, quad, tag, side, reach).items()}
        quad = np.array([rectify.intersect(line[a], line[b])
                         for a, b in (("top", left), ("top", right), ("bottom", right), ("bottom", left))])
    return quad


def invert(coeffs) -> tuple:
    """PIL-style coefficients of the inverse homography."""
    a, b, c, d, e, f, g, h = coeffs
    m = np.linalg.inv(np.array([[a, b, c], [d, e, f], [g, h, 1.0]]))
    m /= m[2, 2]
    return tuple(m.reshape(-1)[:8])


def smooth_track(pos: np.ndarray, value: np.ndarray, grid: np.ndarray, window_mm: float = 6.0) -> np.ndarray:
    """A noisy track value(pos) resampled on `grid` (mm): running median, gaps bridged, ends held."""
    if len(pos) < 5:
        return np.zeros_like(grid)
    order = np.argsort(pos)
    pos, value = pos[order], value[order]
    out = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        near = np.abs(pos - g) < window_mm / 2
        if near.sum() >= 5:
            out[i] = np.median(value[near])
    known = ~np.isnan(out)
    out = np.interp(grid, grid[known], out[known])
    return ndi.gaussian_filter1d(out, window_mm / 2 / (grid[1] - grid[0]), mode="nearest")


def edge_bends(photo: np.ndarray, quad, tag: str, side: str) -> dict:
    """How far each edge of the printed panel strays from a straight line, in page mm.

    The paper is not flat (lifted corners, fingers pressing on it), so after the
    homography the panel's edges are still slightly curved. Returns, per edge, the
    offset across the edge (mm, along +x or +y) sampled every millimetre along it.
    """
    to_page = invert(rectify.perspective_coeffs(panel_corners(side), quad))
    x0, y0, x1, y1 = photo_rect(side)
    nominal = {"top": y0, "bottom": y1,
               "outer": x0 if side == "left" else x1, "fold": x1 if side == "left" else x0}
    bends = {}
    for name, pts in detect_edges(photo, quad, tag, side, 40).items():
        xy = rectify.apply_homography(to_page, pts)
        along, across = (xy[:, 0], xy[:, 1]) if name in ("top", "bottom") else (xy[:, 1], xy[:, 0])
        off = across - nominal[name]
        keep = np.abs(off) < 2.0
        grid = np.arange(0.0, PAGE_MM[0 if name in ("top", "bottom") else 1] + 1.0)
        bends[name] = smooth_track(along[keep], off[keep], grid)
    return bends


def page_grid(scale: int = 1) -> tuple:
    """Page-mm coordinates (x, y) of every pixel centre of the page at `scale` x OUT_PX."""
    w, h = OUT_PX[0] * scale, OUT_PX[1] * scale
    x = (np.arange(w, dtype=np.float32) + 0.5) * (PAGE_MM[0] / w)
    y = (np.arange(h, dtype=np.float32) + 0.5) * (PAGE_MM[1] / h)
    return np.broadcast_to(x[None, :], (h, w)), np.broadcast_to(y[:, None], (h, w))


def unbend(x, y, side: str, bends: dict) -> tuple:
    """Page mm of the paper that belongs at (x, y) once the panel's edges are straightened."""
    x0, y0, x1, y1 = photo_rect(side)
    u = np.clip((x - x0) / (x1 - x0), 0.0, 1.0)
    v = np.clip((y - y0) / (y1 - y0), 0.0, 1.0)
    left, right = ("outer", "fold") if side == "left" else ("fold", "outer")

    def at(name, pos):
        return np.interp(pos, np.arange(len(bends[name]), dtype=np.float32), bends[name]).astype(np.float32)

    dy = (1.0 - v) * at("top", x) + v * at("bottom", x)
    dx = (1.0 - u) * at(left, y) + u * at(right, y)
    return x + dx, y + dy


def sample_photo(photo: np.ndarray, quad, side: str, x, y, scale: int = 2) -> np.ndarray:
    """The photo at page positions (x, y) in mm (arrays at `scale` x the output size).

    Returns float32 RGB at the output size (box-filtered down by `scale`).
    """
    a, b, c, d, e, f, g, h = rectify.perspective_coeffs(panel_corners(side), quad)
    den = g * x + h * y + 1.0
    px = ((a * x + b * y + c) / den).astype(np.float32)
    py = ((d * x + e * y + f) / den).astype(np.float32)
    rows, cols = px.shape
    out = np.empty((rows // scale, cols // scale, 3), np.float32)
    for ch in range(3):
        full = ndi.map_coordinates(photo[..., ch], [py, px], order=1, mode="constant", cval=0.0, output=np.float32)
        out[..., ch] = full.reshape(rows // scale, scale, cols // scale, scale).mean(axis=(1, 3))
    return out


# --- 2. register the second view on the first ----------------------------------------------

def detail(view: np.ndarray) -> np.ndarray:
    """Lighting-free detail of a view: its log luminance minus a 1.5 mm blur of the same."""
    lum = np.log(view @ np.array([0.3, 0.6, 0.1], np.float32) + 8.0)
    return lum - ndi.gaussian_filter(lum, 1.5 * K)


def block_matches(ref: np.ndarray, img: np.ndarray, ok: np.ndarray, block: int, step: int, reach: int):
    """Shifts d with img(p + d) ~ ref(p), measured on blocks centred on a grid.

    ref and img are detail images, ok marks pixels that show paper in both. Returns
    (centres (N, 2) as x, y; shifts (N, 2); scores (N,)): score is the normalised
    correlation at the best shift.
    """
    h, w = ref.shape
    window = np.outer(np.hanning(block), np.hanning(block)).astype(np.float32)
    centres, shifts, scores = [], [], []
    for cy in range(block // 2, h - block // 2 + 1, step):
        for cx in range(block // 2, w - block // 2 + 1, step):
            sl = (slice(cy - block // 2, cy + block // 2), slice(cx - block // 2, cx + block // 2))
            good = ok[sl]
            if good.mean() < 0.6:
                continue
            a = ref[sl] * good * window
            b = img[sl] * good * window
            energy = float(np.sqrt((a * a).sum() * (b * b).sum()))
            if energy < 1e-3:
                continue
            corr = np.fft.irfft2(np.conj(np.fft.rfft2(a)) * np.fft.rfft2(b), s=a.shape)
            corr = np.fft.fftshift(corr)
            mid = block // 2
            search = corr[mid - reach:mid + reach + 1, mid - reach:mid + reach + 1]
            i, j = np.unravel_index(np.argmax(search), search.shape)
            if not (0 < i < 2 * reach and 0 < j < 2 * reach):
                continue

            def vertex(lo, at, hi):
                curve = lo - 2 * at + hi
                return 0.5 * (lo - hi) / curve if curve < 0 else 0.0

            dy = i - reach + vertex(search[i - 1, j], search[i, j], search[i + 1, j])
            dx = j - reach + vertex(search[i, j - 1], search[i, j], search[i, j + 1])
            centres.append((cx, cy))
            shifts.append((dx, dy))
            scores.append(search[i, j] / energy)
    return np.array(centres, float), np.array(shifts, float), np.array(scores, float)


def shift_field(centres, shifts, scores, min_score: float = 0.6, smoothing: float = 1.0) -> tuple:
    """A smooth displacement field (dx, dy; output pixels) through the trusted block matches."""
    from scipy.interpolate import RBFInterpolator

    keep = scores >= min_score
    c, s = centres[keep], shifts[keep]
    # Throw out matches that disagree with a quadratic trend, then let a thin-plate spline
    # follow what is left (the paper's bumps are gentle but not polynomial).
    u, v = c[:, 0] / OUT_PX[0], c[:, 1] / OUT_PX[1]
    basis = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)
    good = np.ones(len(c), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(basis[good], s[good], rcond=None)[0]
        resid = np.hypot(*(s - basis @ coef).T)
        good = resid < max(3.0, 2.5 * float(np.std(resid[good])))
    unit = 64.0                                             # spline coordinates in block steps
    spline = RBFInterpolator(c[good] / unit, s[good], kernel="thin_plate_spline", smoothing=smoothing)
    step = 16
    gx = np.arange(step / 2, OUT_PX[0], step)
    gy = np.arange(step / 2, OUT_PX[1], step)
    coarse = spline(np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2) / unit).reshape(len(gy), len(gx), 2)
    resid = np.hypot(*(spline(c[good] / unit) - s[good]).T)
    print(f"    {good.sum()} of {len(scores)} block matches used; shift up to "
          f"{np.abs(s[good]).max() / K:.2f} mm, spline misses them by {resid.mean():.2f} px (worst {resid.max():.2f})")
    # Resample the coarse grid (samples at step/2 + i * step) at every output pixel centre.
    rows = (np.arange(OUT_PX[1]) + 0.5 - step / 2) / step
    cols = (np.arange(OUT_PX[0]) + 0.5 - step / 2) / step
    at = np.meshgrid(rows, cols, indexing="ij")
    return tuple(ndi.map_coordinates(coarse[..., i], at, order=1, mode="nearest").astype(np.float32)
                 for i in range(2))


# --- 3. lighting ---------------------------------------------------------------------------

BG_SCALE = 4                        # paper colour is estimated at 1/4 resolution
BG_SIGMAS_MM = (3.0, 12.0, 40.0)    # fine where bare paper is plentiful, wider where it is not
NEAR_SIGMA_MM = 0.8                 # ... and much finer beside the pop-up and the fingers
LUMA = np.array([0.3, 0.6, 0.1], np.float32)


def paper_colour(view: np.ndarray, usable: np.ndarray, near: np.ndarray) -> np.ndarray:
    """The colour bare paper has (or would have) at every pixel of a rectified view.

    The page is mostly bare cream paper, so its lighting can be read off the paper
    itself: find the pixels that are bare paper, then blur only those (marks carry
    no weight, so the blur bridges print and handwriting). Soft shadows are followed;
    the pale fir silhouettes are not, because paper shows between their needles.

    `near` (0..1) marks the surroundings of the pop-up and the fingers. The light
    there is patchy on a millimetre scale (shadow edges, light falling through the
    fence), so there anything that is no darker than its immediate surroundings and
    has the paper's hue counts as paper, and the blur is a fine one.
    """
    h, w = view.shape[:2]
    s = BG_SCALE
    mm = K / s

    def shrink(a):
        return a.reshape((h // s, s, w // s, s) + a.shape[2:]).mean(axis=(1, 3))

    def blur_paper(paper, sigmas, base=None):
        weight = paper.astype(np.float32)
        bg = np.zeros_like(small) if base is None else base.copy()
        for i, sigma in enumerate(sigmas):
            support = ndi.gaussian_filter(weight, sigma * mm)
            est = np.stack([ndi.gaussian_filter(small[..., c] * weight, sigma * mm) for c in range(3)], -1)
            est /= np.maximum(support, 1e-4)[..., None]
            sure = 1.0 if (base is None and i == 0) else np.clip((support - 0.1) / 0.3, 0.0, 1.0)[..., None]
            bg += (est - bg) * sure
        return bg

    small = shrink(view)
    ok = shrink(usable.astype(np.float32)) > 0.999
    lum = small @ LUMA
    top = ndi.percentile_filter(np.where(ok, lum, 0.0), 85, size=int(round(9.0 * mm)) | 1)
    paper = ok & (lum > 0.94 * top)
    wide_first = tuple(reversed(BG_SIGMAS_MM))
    bg = blur_paper(paper, wide_first)
    ratio = small / np.maximum(bg, 1.0)
    paper = ndi.binary_erosion(ok & (ratio.min(axis=-1) > 0.955) & (ratio.max(axis=-1) < 1.06))
    bg = blur_paper(paper, wide_first)

    zone = shrink(near)
    if zone.any():
        ratio = small / np.maximum(bg, 1.0)
        top = ndi.percentile_filter(np.where(ok, lum, 0.0), 85, size=int(round(2.5 * mm)) | 1)
        same_hue = ratio.max(axis=-1) < 1.035 * ratio.min(axis=-1)
        local = ok & (lum > 0.965 * top) & same_hue & (ratio.min(axis=-1) > 0.6)
        fine = blur_paper(local, (NEAR_SIGMA_MM,), base=bg)
        bg += (fine - bg) * zone[..., None]
    out = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(bg[..., c]), mode="F")
                               .resize((w, h), Image.Resampling.BICUBIC)) for c in range(3)], axis=-1)
    return np.maximum(out, 1.0)


# --- 4. what each view may be used for -------------------------------------------------------

def disc(cx: float, cy: float, r: float, n: int = 40) -> list:
    return [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in np.linspace(0.0, 2 * np.pi, n, endpoint=False)]


STICKER = disc(124.9, 86.44, 15.6)   # the envelope seal on the right page's outer edge
# (feather mm, patchy, polygon in page mm) around everything in a view that is not flat, evenly
# lit page: the pop-up and its shadows, fingers, the sticker, the part outside the frame. The
# view fades out over the feather distance before the polygon; tight ones hug handwriting.
# `patchy` says that the thing also disturbs the light around it (see paper_colour).
BAD = {
    ("front", "left"): [
        # pop-up, with the shadows it throws to the left; the grey-blue star is left to the other view
        (1.0, True, [(89.42, 0), (89.42, 8.62), (87.8, 10.63), (87.8, 23.69), (74.66, 23.69), (74.66, 29.71),
             (68.6, 31.22), (67.39, 44.77), (67.39, 77.91), (72.14, 80.42), (72.64, 92.97), (73.0, 97.5),
             (75.2, 100.6), (79.72, 101.0), (84.77, 104.5), (89.82, 109.0), (94.88, 113.5), (99.93, 117.5),
             (104.78, 120.8), (109.33, 122.39), (109.63, 126.1), (112.06, 127.61), (115.59, 131.12),
             (119.13, 133.63), (122.67, 136.34), (127, 138.65), (127, 0)]),
        # thumb on the bottom edge
        (0.8, True, [(31.81, 178), (32.02, 172.29), (33.23, 169.28), (35.76, 166.56), (40.3, 165.06),
             (44.85, 165.26), (48.19, 167.27), (51.22, 170.78), (53.24, 175.3), (54.25, 178)]),
    ],
    ("back", "left"): [
        # two fingers on the top edge, then the pop-up
        (1.5, True, [(69.1, 0), (69.61, 7.62), (72.14, 13.64), (76.68, 17.66), (81.74, 18.67), (86.79, 17.16),
             (90.33, 12.14), (92.65, 5.61), (92.65, 0)]),
        (1.5, True, [(107.51, 0), (108.52, 5.61), (112.06, 10.63), (118.12, 12.64), (127, 12.64), (127, 0)]),
        (1.5, True, [(127, 38.24), (120.14, 41.26), (114.08, 44.77), (108.01, 48.29), (102.96, 54.81),
             (97.91, 57.82), (94.37, 61.84), (90.83, 68.87), (86.79, 73.39), (81.74, 78.41), (77.69, 77.4),
             (73.65, 78.41), (70.62, 83.93), (70.12, 95.98), (71.63, 100.5), (67.59, 103.01), (66.58, 110.04),
             (66.58, 178), (127, 178)]),
    ],
    ("back", "right"): [
        # finger on the corner at the fold
        (1.5, True, [(0, 0), (0, 10.63), (3.32, 10.13), (5.84, 7.62), (6.85, 0)]),
        # finger on MERRY: hugs the E on its left; the two Rs under and beside it come from the other view
        (0.3, True, [(28.19, 0), (28.19, 6.62), (28.75, 8.72), (29.55, 10.18), (30.21, 11.18), (30.81, 12.29),
             (31.62, 12.99), (32.28, 14.05), (33.18, 14.8), (33.99, 15.25), (34.7, 16.66), (45.6, 16.66),
             (45.6, 10.93), (46.3, 9.13), (47.31, 6.62), (47.41, 0)]),
        # pop-up
        (1.5, True, [(0, 40.25), (7.86, 44.27), (20.98, 56.82), (25.01, 58.33), (28.54, 63.85), (33.08, 65.86),
             (36.62, 68.37), (39.14, 74.39), (45.19, 76.9), (51.25, 76.4), (54.78, 79.91), (54.78, 97.99),
             (58.31, 101), (58.81, 121.08), (54.27, 127.1), (47.21, 136.14), (43.17, 141.16), (43.17, 146.68),
             (49.73, 147.69), (54.78, 155.22), (54.27, 167.27), (49.73, 173.29), (49.73, 178), (0, 178)]),
        (1.5, False, STICKER),
    ],
    ("front", "right"): [
        # pop-up; generous on the right, where the other view is clear anyway
        (1.0, True, [(0, 0), (31.07, 0), (31.07, 5.61), (33.29, 7.62), (33.59, 12.64), (34.29, 15.15),
             (35.4, 18.16), (37.12, 20.67), (60.33, 20.67), (60.33, 59.83), (56.29, 63.85), (56.29, 77.91),
             (53.26, 79.91), (53.26, 97.48), (50.74, 99.99), (47.71, 96.98), (42.16, 102), (37.12, 106.52),
             (34.6, 110.04), (27.03, 118.07), (22.49, 121.08), (14.42, 126.6), (12.9, 129.11), (5.34, 133.13),
             (4.83, 135.14), (0, 135.64)]),
        # above the two Rs this view is blurred pop-up and shadow
        (0.4, False, [(28.04, 0), (48.22, 0), (48.22, 10.03), (28.04, 10.03)]),
        (0.3, False, [(33.08, 8.93), (36.62, 8.93), (36.62, 10.13), (35.1, 10.53), (34.95, 12.14),
             (33.08, 13.14)]),
        # thumb on the bottom edge
        (1.5, True, [(67.39, 178), (69.41, 165.26), (76.47, 156.22), (86.56, 154.21), (93.62, 160.24),
             (94.63, 178)]),
        # outside the photo's frame
        (0.6, False, [(0, 176.3), (30.06, 174.1), (60.33, 172.29), (90.6, 170.88), (127, 169.38), (127, 178),
             (0, 178)]),
        # two hairs and a speck lying on the page
        (0.5, False, [(14.72, 139.66), (16.03, 139.66), (16.44, 149.19), (15.12, 149.19)]),
        (0.5, False, [(28.04, 151.7), (30.06, 151.7), (30.06, 157.03), (27.74, 157.03)]),
        (0.4, False, [(18.15, 146.28), (19.36, 146.28), (19.36, 147.49), (18.15, 147.49)]),
        # the tips of a grey-blue star that the frame cuts off
        (1.0, False, [(17.95, 169.07), (36.11, 169.07), (36.11, 178), (17.95, 178)]),
        (1.5, False, STICKER),
    ],
}


NEAR_MM = (10.0, 14.0)              # the fine lighting estimate is used this close to a pop-up or finger
                                    # polygon (fully, fading to nothing)


def near_mask(tag: str, side: str) -> np.ndarray:
    """0..1: how much the surroundings of the pop-up and fingers count as `near` (see paper_colour)."""
    canvas = Image.new("L", OUT_PX, 0)
    for _, patchy, poly in BAD[(tag, side)]:
        if patchy:
            ImageDraw.Draw(canvas).polygon([(x * K, y * K) for x, y in poly], fill=255)
    dist = ndi.distance_transform_edt(np.asarray(canvas) == 0) / K
    return np.clip((NEAR_MM[1] - dist) / (NEAR_MM[1] - NEAR_MM[0]), 0.0, 1.0).astype(np.float32)


def bad_mask(tag: str, side: str) -> np.ndarray:
    """Everything in a view that must not be used (bool, output size)."""
    return trust(tag, side) == 0.0


def trust(tag: str, side: str) -> np.ndarray:
    """Weight of a view: 0 in its bad regions, rising to 1 over each one's feather distance."""
    out = np.ones(OUT_PX[::-1], np.float32)
    for feather, _, poly in BAD[(tag, side)]:
        canvas = Image.new("L", OUT_PX, 0)
        ImageDraw.Draw(canvas).polygon([(x * K, y * K) for x, y in poly], fill=255)
        t = np.clip(ndi.distance_transform_edt(np.asarray(canvas) == 0) / (feather * K), 0.0, 1.0)
        out *= (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return out


# --- 5. compose ------------------------------------------------------------------------------

PAPER_TONE = (243.0, 231.0, 219.0)  # the panel's cream in neutral light
MARGIN_TONE = (252.0, 251.0, 248.0)  # the white margin
PRIMARY = {"left": "front", "right": "back"}        # the view all of a page's handwriting is taken from
SECONDARY = {"left": "back", "right": "front"}      # ... and the one that fills its gaps
# Each photo is sharp near the camera and soft at the far end, and the two were taken from
# opposite ends. So beyond the handwriting, in the stretch (y0, y1; page mm) that is far from
# the first view's camera, the second view leads and the first one fills its gaps.
SECOND_LEADS = {"left": (-10.0, 65.0), "right": (111.0, 190.0)}
LEAD_FEATHER_MM = 3.0
STRAY_MARGIN_MM = 1.5               # how far into the panel stray bits of photographed margin are looked for


def grain(seed: int) -> np.ndarray:
    """Bare paper (float RGB around 1) with the faint grain the flat-fielded photos have.

    Measured on plain stretches of the finished pages: luminance wobbles by about 0.5 %
    (most of it a few pixels across) and red against blue by about 0.4 %.
    """
    rng = np.random.default_rng(seed)
    shape = OUT_PX[::-1]

    def noise(sigma, std):
        n = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma) if sigma else \
            rng.standard_normal(shape).astype(np.float32)
        return n * (std / n.std())

    lum = noise(3.0, 0.004) + noise(0, 0.002)
    tint = noise(3.0, 0.002)
    return 1.0 + np.stack([lum + tint, lum, lum - tint], axis=-1)


def compose(side: str, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Blend two flat-fielded views (paper = 1) into the finished page (uint8 RGB).

    Where neither view shows the page (under the pop-up, the sticker and a few
    finger tips) it is left as bare paper.
    """
    x, y = page_grid()
    y0, y1 = SECOND_LEADS[side]
    lead = np.clip(np.minimum(y - y0, y1 - y) / LEAD_FEATHER_MM, 0.0, 1.0)
    lead = lead * lead * (3.0 - 2.0 * lead)
    t1, t2 = trust(PRIMARY[side], side), trust(SECONDARY[side], side)
    w1 = t1 * (1.0 - lead * t2)
    w2 = np.minimum(t2, 1.0 - w1)
    w1, w2 = w1[..., None], w2[..., None]
    page = w1 * first + w2 * second + (1.0 - w1 - w2) * grain({"left": 7, "right": 8}[side])
    # The margin is redrawn, so that it is clean and straight. Where the paper was bent the
    # photographed margin can still reach a little way into the panel: it is whiter and bluer
    # than anything printed, and is painted over with bare paper.
    x0, y0, x1, y1 = print_rect(side)
    inside = np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y))
    stray = np.clip((page.min(axis=-1) - 1.02) / 0.03, 0.0, 1.0) * np.clip((page[..., 2] - 1.05) / 0.04, 0.0, 1.0)
    stray = ndi.maximum_filter(stray, 5) * np.clip((STRAY_MARGIN_MM - inside) / 0.3, 0.0, 1.0)
    page += (grain({"left": 9, "right": 10}[side]) - page) * stray[..., None]
    page *= np.array(PAPER_TONE, np.float32)
    margin = np.clip(0.5 - inside * K, 0.0, 1.0)[..., None]
    page += (np.array(MARGIN_TONE, np.float32) - page) * margin
    return np.clip(page, 0, 255).round().astype(np.uint8)


# Pen strokes redrawn because no photo shows them (see the module docstring):
# side -> list of (polyline in output pixels, width in pixels, pixel to take the ink colour from).
RESTORED_STROKES = {
    "right": [
        ([(361, 146), (360, 131), (360, 119), (372, 116.5), (386, 114)], 3.4, (361, 166)),
    ],
}


def restore_strokes(side: str, page: np.ndarray) -> np.ndarray:
    """Draw the RESTORED_STROKES for this page onto the finished uint8 RGB page."""
    ss = 4
    out = page.astype(np.float32)
    for points, width, ink_at in RESTORED_STROKES.get(side, []):
        mask = Image.new("L", (page.shape[1] * ss, page.shape[0] * ss), 0)
        draw = ImageDraw.Draw(mask)
        scaled = [(x * ss, y * ss) for x, y in points]
        draw.line(scaled, fill=255, width=int(round(width * ss)), joint="curve")
        for x, y in (scaled[0], scaled[-1]):       # round ends, like a pen
            r = width * ss / 2
            draw.ellipse([x - r, y - r, x + r, y + r], fill=255)
        cover = np.asarray(mask.resize((page.shape[1], page.shape[0]), Image.Resampling.BOX), np.float32) / 255.0
        cover = ndi.gaussian_filter(cover, 0.7)[..., None] * 0.92
        ix, iy = ink_at
        ink = page[iy - 1:iy + 2, ix - 1:ix + 2].reshape(-1, 3).min(axis=0).astype(np.float32)
        out = out * (1.0 - cover) + ink * cover
    return np.clip(out, 0, 255).round().astype(np.uint8)


def load(tag: str) -> np.ndarray:
    return np.asarray(Image.open(PHOTOS[tag]).convert("RGB"))


def main() -> None:
    debug = os.environ.get("PAGES_DEBUG")
    geometry, views = {}, {}

    def rectified(photo, tag, side, shift=None):
        if (tag, side) not in geometry:
            quad = fit_panel_quad(photo, tag, side)
            geometry[(tag, side)] = quad, edge_bends(photo, quad, tag, side)
        quad, bends = geometry[(tag, side)]
        x, y = page_grid(2)
        if shift is not None:
            x = x + np.repeat(np.repeat(shift[0], 2, axis=0), 2, axis=1) / K
            y = y + np.repeat(np.repeat(shift[1], 2, axis=0), 2, axis=1) / K
        return sample_photo(photo, quad, side, *unbend(x, y, side, bends))

    def flat(view, tag, side):
        usable = ~ndi.binary_dilation(bad_mask(tag, side), iterations=int(K))
        return view / paper_colour(view, usable, near_mask(tag, side))

    # Each photo is 36 MP: hold one at a time.
    for tag in ("front", "back"):
        photo = load(tag)
        for side in SIDES:
            views[(tag, side)] = rectified(photo, tag, side)
        del photo
    shifts = {}
    for side in SIDES:
        first, second = views[(PRIMARY[side], side)], views.pop((SECONDARY[side], side))
        ok = ~(bad_mask(PRIMARY[side], side) | bad_mask(SECONDARY[side], side))
        print(f"  {side}: registering the {SECONDARY[side]} view on the {PRIMARY[side]} view")
        shifts[side] = shift_field(*block_matches(detail(first), detail(second), ok, 192, 64, 48))
    for tag in ("back", "front"):
        photo = load(tag)
        for side in SIDES:
            if SECONDARY[side] == tag:
                views[(tag, side)] = rectified(photo, tag, side, shifts[side])
        del photo
    for side in SIDES:
        layers = []
        for tag in (PRIMARY[side], SECONDARY[side]):
            view = views.pop((tag, side))
            if debug:
                Image.fromarray(view.clip(0, 255).astype(np.uint8)).save(f"{debug}/view_{tag}_{side}.jpg", quality=92)
            layers.append(flat(view, tag, side))
            if debug:
                Image.fromarray((layers[-1] * 230).clip(0, 255).astype(np.uint8)).save(
                    f"{debug}/flat_{tag}_{side}.jpg", quality=92)
        save_flat(f"page_{side}", restore_strokes(side, compose(side, *layers)), PAGE_MM)
