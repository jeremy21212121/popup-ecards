"""Christmas-tree slices for card1: the big fir ("tree") and the little fir ("tree_small").

Both are authored in millimetres (s along the slice, h up from the card) as
laser-cut coloured card: flat colour, crisp edges, no shading.

The big fir follows the real slice. The half-closed reference photo shows one
slice almost flat; rectified to slice millimetres it gave the outline of the
upswept boughs (OUTLINE, digitised down the left side and mirrored), the round
window with its soft point and in-turned feet, and the kinds and places of the
cut-outs: stars, tulips, dots and two candles. Two things differ from the real
slice on purpose:

- It is drawn 10 % narrower, on a 95 mm tall canvas, and then printed
  PRINT_SCALE larger (see below), which restores the real width and brings
  the boughs out to the garland that hangs on them.
- The real slice carries a half-fir outside the garland on each side; here
  those are the separate "tree_small" texture, and the legs get a short
  fringe of needle tufts instead.
- The ribbon panel and bow of the present, which lie in the same plane, are a
  separate darker-green island inside the window.

Shapes are rasterised 4x oversize as binary masks and cleaned the way a laser
kerf would: tips are rounded to TIP_MM, notches and the bow keep at least
MIN_FEATURE_MM. The build then checks that every cut-out sits clear of the
outline, of its neighbours and of the slot axis, that the island keeps its
gap, and that the fir stays inside the fence. The masks are box-filtered down
to the texture size.

Run with:  python3 tools/build_assets.py tree
"""
import math

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator

from lib.alpha import lint_thin_features, save_slice
from lib.svgraster import SliceCanvas

# ---- colours (albedo, as the card looks in neutral light) -------------------
TREE_GREEN = (0x34, 0xA2, 0x62)
RIBBON_GREEN = (0x1F, 0x7A, 0x45)

# ---- size on the card --------------------------------------------------------
# Everything below is drawn in the millimetres of a 95 mm tree. A camera
# fitted to the angled photo puts the real tree top about 115 mm above the
# page, so the tree and the present are printed this much larger: 116 mm
# tall, with the widest boughs reaching through the garland's towers as on
# the card. Heights quoted "on the card" below are drawing heights times this.
PRINT_SCALE = 1.22

# ---- raster settings --------------------------------------------------------
SS = 4                    # mask oversampling
MIN_FEATURE_MM = 0.8      # narrowest notch and island detail kept (lint limit is 0.7)
TIP_MM = 0.7              # needle tips are blunted to this width rather than left hair-thin
GRAIN = 0.007             # paper grain, sigma as a fraction of luminance
GRAIN_PX = 2              # grain cell size in texture pixels (about the fibre scale; also compresses better)
GRAIN_CLIP = 0.014        # hard limit; 8-bit rounding adds up to 0.5 % on the dark red (the brief allows 2 %)

# ---- big fir ----------------------------------------------------------------
TIP_H = 95.4              # drawn tip; lands on h = 95 once the point is blunted
MAX_S = 24.7              # all paper stays inside |s| <= 25 (fence crosses at 26.5)
AXIS_CLEAR = 1.5          # solid paper this far either side of the slot axis, window to spire
# Left edge of the tip, as (s, h); OUTLINE carries on from its last point.
SPIRE = [(0.0, TIP_H), (-0.5, 94.6), (-1.0, 93.9), (-1.38, 93.2), (-1.58, 92.6)]
# Left edge of the fir from under the tip down to the shoulder, as (s, h).
# Digitised from the rectified half-closed photo, then narrowed to 0.9 in s
# (the first two points are eased out so the spire stays 3 mm wide for the slot).
OUTLINE = [
    (-1.62, 92.20), (-1.62, 90.62), (-1.84, 90.39), (-2.25, 90.63), (-2.51, 90.62), (-2.70, 90.33),
    (-2.92, 89.50), (-2.84, 88.33), (-2.33, 87.39), (-2.25, 87.08), (-2.25, 86.67), (-2.40, 86.41),
    (-2.81, 86.16), (-3.11, 86.16), (-3.42, 86.42), (-4.54, 87.83), (-4.99, 88.13), (-5.17, 88.44),
    (-5.55, 88.59), (-5.74, 88.29), (-5.75, 87.29), (-5.39, 85.50), (-5.11, 84.79), (-4.20, 83.67),
    (-4.07, 83.38), (-4.02, 82.54), (-4.16, 82.13), (-4.46, 82.03), (-5.10, 82.26), (-5.40, 82.17),
    (-5.46, 82.04), (-5.43, 81.54), (-5.21, 81.12), (-5.04, 80.38), (-4.35, 79.50), (-4.26, 79.04),
    (-4.38, 78.75), (-4.57, 78.62), (-5.06, 78.71), (-5.51, 78.92), (-5.85, 78.85), (-5.90, 77.62),
    (-5.82, 77.29), (-5.51, 76.75), (-5.48, 76.42), (-6.03, 75.42), (-6.41, 75.29), (-6.71, 75.06),
    (-7.04, 74.38), (-6.92, 74.04), (-6.32, 73.62), (-5.43, 72.46), (-5.24, 72.04), (-5.29, 71.79),
    (-5.70, 71.61), (-6.15, 71.64), (-6.60, 71.76), (-7.46, 72.31), (-7.73, 72.37), (-8.62, 73.54),
    (-9.22, 74.60), (-10.01, 75.20), (-10.39, 75.25), (-10.72, 75.08), (-10.81, 74.92), (-10.58, 73.79),
    (-10.29, 73.25), (-9.33, 72.00), (-9.18, 71.58), (-9.20, 71.25), (-9.41, 71.15), (-9.86, 71.33),
    (-10.28, 71.33), (-10.69, 71.75), (-10.99, 71.79), (-11.20, 72.00), (-11.74, 72.18), (-12.00, 72.09),
    (-12.09, 71.79), (-11.88, 71.08), (-10.38, 68.42), (-10.15, 67.83), (-10.17, 67.46), (-10.43, 67.32),
    (-10.95, 67.32), (-11.40, 67.52), (-11.78, 67.75), (-11.89, 67.98), (-12.19, 68.04), (-12.64, 68.55),
    (-14.36, 69.67), (-14.92, 69.72), (-15.23, 69.64), (-15.49, 69.47), (-15.61, 69.25), (-15.61, 68.58),
    (-15.29, 67.62), (-14.41, 66.08), (-13.43, 65.00), (-11.85, 63.97), (-11.17, 63.41), (-10.71, 62.83),
    (-10.68, 62.54), (-10.78, 62.38), (-11.40, 62.21), (-12.75, 62.68), (-14.89, 63.71), (-15.04, 63.69),
    (-15.09, 63.50), (-14.94, 63.08), (-14.53, 62.54), (-13.93, 62.00), (-12.45, 60.35), (-12.18, 59.75),
    (-12.14, 59.42), (-12.26, 59.29), (-12.86, 59.09), (-13.24, 59.09), (-13.91, 59.34), (-14.07, 59.25),
    (-14.19, 59.00), (-12.83, 57.91), (-11.55, 57.10), (-10.71, 56.29), (-10.60, 55.96), (-10.65, 55.75),
    (-10.91, 55.43), (-11.33, 55.36), (-13.54, 55.67), (-13.84, 55.62), (-14.15, 55.38), (-14.00, 55.00),
    (-13.42, 54.48), (-12.36, 53.21), (-12.27, 52.75), (-12.56, 52.57), (-13.54, 52.76), (-16.65, 54.65),
    (-16.99, 54.67), (-18.79, 55.49), (-19.76, 55.64), (-20.29, 55.46), (-20.51, 55.17), (-20.47, 54.83),
    (-19.50, 53.70), (-19.09, 53.43), (-18.07, 53.03), (-16.61, 51.88), (-15.79, 51.42), (-14.89, 50.64),
    (-14.29, 50.01), (-13.32, 48.38), (-13.39, 48.25), (-13.65, 48.16), (-14.78, 48.46), (-15.11, 48.67),
    (-16.76, 49.25), (-18.15, 50.06), (-18.70, 50.21), (-19.61, 50.71), (-20.59, 50.67), (-21.22, 50.33),
    (-21.23, 50.12), (-20.74, 49.58), (-19.50, 48.76), (-18.86, 47.96), (-18.94, 47.75), (-19.24, 47.59),
    (-20.66, 47.20), (-20.96, 46.92), (-20.96, 46.77), (-20.18, 46.21), (-19.01, 45.63), (-18.07, 45.36),
    (-17.14, 45.34), (-16.89, 45.12), (-16.90, 44.79), (-17.21, 44.21), (-17.66, 44.00), (-18.60, 43.92),
    (-18.85, 43.62), (-18.74, 43.46), (-17.29, 42.44), (-17.02, 41.83), (-17.04, 41.25), (-17.18, 41.00),
    (-17.36, 40.90), (-17.89, 40.79), (-18.60, 40.84), (-19.12, 41.03), (-20.06, 41.58), (-20.48, 41.49),
    (-21.11, 41.79), (-21.49, 41.76), (-21.09, 40.96), (-21.00, 40.54), (-21.15, 40.45), (-21.71, 40.49),
    (-22.12, 40.65), (-22.45, 40.58), (-22.46, 40.46), (-22.11, 39.83), (-22.20, 39.58), (-23.18, 39.53),
    (-24.56, 39.84), (-24.92, 39.50), (-24.53, 39.16), (-22.46, 38.18), (-21.65, 37.67), (-21.60, 37.50),
    (-21.71, 37.36), (-22.76, 37.25), (-23.03, 37.04), (-23.05, 36.92), (-22.73, 36.61), (-22.35, 36.50),
    (-20.96, 35.47),
]
LEG_OUTER = 21.2          # solid outer edge of each leg (the fringe stands out from it)
LEG_TOP = 33.6            # where that edge takes over from OUTLINE
FRINGE_TOP = 31.4         # root height of the highest fringe tuft
FRINGE_CYCLE = [1.0, 0.72, 0.9, 0.62]     # relative reach of successive tufts
FRINGE_SEED = {1: 41, -1: 42}             # random streams, right and left leg

# Window: a tall pointed arch over a round belly. On the card its point is
# 67 mm up and the present hangs in it; the same camera fit gave both.
# WIN_ARCH is the arch's half-width at each height, from the widest point up
# to the apex; it narrows early enough to stay clear of the bough notches.
WIN_ARCH = [(23.0, 18.2), (26.0, 18.1), (29.0, 17.5), (33.0, 16.2), (37.0, 14.4), (41.0, 12.2),
            (45.0, 9.8), (48.5, 7.4), (51.0, 5.2), (53.0, 3.0), (55.0, 0.0)]
WIN_WIDE_H, WIN_HALF_W = WIN_ARCH[0]
WIN_APEX_H = WIN_ARCH[-1][0]
WIN_BOTTOM_H = -0.5       # lowest point of the round (hidden behind the ribbon panel)
FOOT_END_S = 14.0         # the feet turn in under the window and stop here, clear of the panel
TOE_ROUND = 1.0           # rounding of the toe's upper corner

# Ribbon panel and bow (the island). Present walls cross it at s = +-9.
PANEL_HALF_W = 11.5
PANEL_H = (0.5, 39.5)     # the box hangs on its upper part; below the box it shows as the present's green stand
KNOT = (0.0, 41.8)        # centre of the bow's knot
BOW_SCALE = 0.8           # the bow is drawn in a 10 mm frame and shrunk to fit under the arch's point
LOOP_WIDTH = 1.5          # ribbon width of the bow loops
ISLAND_GAP_MM = 1.0       # required clear gap between island and tree

# Cut-outs: (kind, s, h, size, angle_deg), placed as on the real slice. The
# real halves mirror each other; ours differ a little so the two crossed
# slices do not look stamped from one die.
CUTOUTS = [
    # left half -------------------------------------------------------------
    ("star", -2.9, 76.6, 1.15, -8), ("tulip", -5.6, 68.6, 1.45, 6), ("tulip", -5.5, 64.7, 1.35, -8),
    ("dot", -9.3, 64.8, 0.6, 0), ("dot", -7.9, 62.5, 0.5, 0), ("dot", -3.1, 62.3, 0.55, 0),
    ("tulip", -8.9, 60.0, 1.25, 4), ("star", -4.8, 59.1, 1.65, 5), ("tulip", -8.2, 56.4, 1.3, -3),
    ("dot", -5.5, 56.1, 0.5, 0), ("dot", -4.6, 54.4, 0.5, 0), ("tulip", -16.3, 5.8, 0.95, 0),
    ("tulip", -16.2, 2.55, 0.95, 0), ("dot", -18.6, 7.3, 0.65, 0),
    # right half ------------------------------------------------------------
    ("star", 3.1, 76.3, 1.15, 10), ("tulip", 5.8, 68.6, 1.45, -5), ("tulip", 5.3, 64.5, 1.35, 10),
    ("dot", 9.0, 65.2, 0.55, 0), ("dot", 7.9, 62.4, 0.5, 0), ("dot", 3.2, 61.9, 0.5, 0),
    ("tulip", 9.0, 59.9, 1.3, -6), ("star", 5.0, 58.8, 1.7, -4), ("tulip", 8.25, 56.2, 1.25, 4),
    ("dot", 5.6, 56.0, 0.5, 0), ("dot", 5.3, 54.0, 0.5, 0), ("tulip", 16.4, 5.7, 0.95, 0),
    ("tulip", 16.2, 2.5, 0.95, 0), ("dot", 18.7, 6.9, 0.65, 0),
]

# ---- small fir --------------------------------------------------------------
SMALL_TIP_H = 32.5         # drawn tip; lands on h = 32 once blunted
# Solid body, right half: (h, half-width), top to bottom; a stub of trunk shows below the skirt.
SMALL_CORE = [(30.2, 0.95), (20.0, 1.5), (6.0, 2.2), (5.0, 2.2), (4.2, 1.35), (0.0, 1.35)]
# Needle tufts down the right side: (root h, how far out the tip reaches, angle above horizontal).
SMALL_TUFTS = [(26.6, 2.7, 46), (23.7, 3.8, 42), (20.8, 3.6, 38), (17.9, 4.9, 36),
               (15.0, 4.6, 33), (12.1, 5.9, 31), (9.2, 5.5, 28), (6.6, 6.3, 22)]
SMALL_TUFT_W = 2.2         # width of a tuft where it leaves the body
SMALL_MAX_S = 6.2
SMALL_SEED = 77            # jitter, so the two sides differ a little
SMALL_AXIS_CLEAR = 1.0     # its twin crosses on the axis


# ---- raster helpers (shared with present.py) -------------------------------

def hires(canvas: SliceCanvas) -> SliceCanvas:
    """The same canvas at SS times the resolution, for drawing binary masks."""
    return SliceCanvas(canvas.s_min, canvas.s_max, canvas.h_max, canvas.h_min,
                       px_per_mm=canvas.px_per_mm * SS, pad_px=canvas.pad_px * SS, supersample=1)


def draw_mask(hi: SliceCanvas, body: str) -> np.ndarray:
    """Rasterise SVG shapes (any fill) to a boolean mask at the oversampled size."""
    return hi.render(body)[..., 3] >= 128


def _radius_px(hi: SliceCanvas, mm: float) -> float:
    return mm * hi.px_per_mm


def erode(mask: np.ndarray, r_px: float) -> np.ndarray:
    return ndi.distance_transform_edt(mask) > r_px


def dilate(mask: np.ndarray, r_px: float) -> np.ndarray:
    return ndi.distance_transform_edt(~mask) <= r_px


def open_paper(mask: np.ndarray, hi: SliceCanvas, mm: float = MIN_FEATURE_MM) -> np.ndarray:
    """Remove paper narrower than mm (blunts needle tips to that width)."""
    r = _radius_px(hi, mm / 2)
    return dilate(erode(mask, r), r)


def close_gaps(mask: np.ndarray, hi: SliceCanvas, mm: float = MIN_FEATURE_MM) -> np.ndarray:
    """Fill gaps narrower than mm (rounds the roots of notches)."""
    r = _radius_px(hi, mm / 2)
    return erode(dilate(mask, r), r)


def above_base(mask: np.ndarray, hi: SliceCanvas) -> np.ndarray:
    """Drop anything drawn below h = 0, where the slice meets the card."""
    out = mask.copy()
    out[int(round(hi.anchor_px[1])):] = False
    return out


def coverage(mask: np.ndarray) -> np.ndarray:
    """Box-filter an oversampled mask down to final resolution, as coverage in [0, 1]."""
    h, w = mask.shape
    return mask.reshape(h // SS, SS, w // SS, SS).mean(axis=(1, 3), dtype=np.float32)


def compose(layers, seed: int) -> np.ndarray:
    """Flatten [(coverage, rgb), ...] into straight-alpha RGBA with faint paper grain."""
    total = np.zeros_like(layers[0][0])
    rgb = np.zeros(total.shape + (3,), np.float32)
    for cov, colour in layers:
        total += cov
        rgb += cov[..., None] * np.array(colour, np.float32)
    rgb /= np.maximum(total, 1e-6)[..., None]
    rng = np.random.default_rng(seed)
    h, w = total.shape
    cells = rng.standard_normal(((h + 1) // GRAIN_PX, (w + 1) // GRAIN_PX)).astype(np.float32)
    grain = np.clip(np.kron(cells, np.ones((GRAIN_PX, GRAIN_PX), np.float32))[:h, :w] * GRAIN, -GRAIN_CLIP, GRAIN_CLIP)
    rgb = np.clip(rgb * (1.0 + grain[..., None]), 0, 255)
    alpha = np.clip(total, 0, 1) * 255.0
    return np.concatenate([rgb, alpha[..., None]], axis=-1).round().astype(np.uint8)


def component_count(rgba: np.ndarray) -> int:
    """Number of separate pieces of paper (8-connected)."""
    return ndi.label(rgba[..., 3] >= 128, structure=np.ones((3, 3)))[1]


# ---- SVG shape helpers ------------------------------------------------------

def path(points) -> str:
    d = "M" + " L".join(f"{x:.3f},{y:.3f}" for x, y in points) + " Z"
    return f'<path d="{d}" fill="#fff"/>'


def mirrored(points):
    return [(-x, y) for x, y in points]


def interp(profile, h: float) -> float:
    """Piecewise-linear lookup in a (h, value) table sorted from top to bottom."""
    hs = [p[0] for p in profile][::-1]
    vs = [p[1] for p in profile][::-1]
    return float(np.interp(h, hs, vs))


def bezier(ctrl, n: int):
    """n + 1 points along a Bezier curve of any degree (de Casteljau)."""
    pts = []
    for i in range(n + 1):
        t, level = i / n, [np.array(c, float) for c in ctrl]
        while len(level) > 1:
            level = [(1 - t) * a + t * b for a, b in zip(level, level[1:])]
        pts.append((float(level[0][0]), float(level[0][1])))
    return pts


def tuft(root_s, root_h, angle_deg, reach, width, side, curl=0.12, n=9):
    """One needle tuft as a polygon: a tapering finger that sweeps up toward its tip.

    It leaves the body at (root_s, root_h) pointing outward at angle_deg above
    horizontal and ends reach mm further out, still TIP_MM wide so that the
    kerf clean-up rounds the end instead of shortening it. side is +1 (right)
    or -1 (left).
    """
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    length = (reach - 0.5 * TIP_MM) / (ca - curl * sa)
    pts = []
    for edge, order in ((0.85, range(-2, n + 1)), (-1.15, range(n, -3, -1))):
        for i in order:
            t = i / n
            u = t * length
            tt = max(t, 0.0)
            off = curl * length * tt * tt + edge * 0.5 * (TIP_MM + (width - TIP_MM) * (1.0 - tt))
            pts.append((root_s + side * (u * ca - off * sa), root_h + u * sa + off * ca))
    return pts


def star(cx, cy, r, rot_deg=0.0, inner=0.5):
    pts = []
    for i in range(10):
        ang = math.radians(90 + rot_deg + 36 * i)
        rad = r if i % 2 == 0 else r * inner
        pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    return path(pts)


def cutout_svg(kind, s, h, size, angle) -> str:
    """SVG for one cut-out centred on (s, h). size is a radius-like scale in mm."""
    place = f'transform="translate({s:.3f},{h:.3f}) rotate({angle:.1f})"'
    k = size
    if kind == "dot":
        return f'<circle cx="{s:.3f}" cy="{h:.3f}" r="{size:.3f}" fill="#fff"/>'
    if kind == "star":
        return star(s, h, size, angle)
    if kind == "tulip":      # bell-like flower: domed top, a tooth of paper rising into its mouth
        b = 1.1 * k
        d = (f"M0,{b:.3f} C{0.6 * k:.3f},{0.95 * b:.3f} {k:.3f},{0.45 * b:.3f} {k:.3f},{-0.2 * b:.3f} "
             f"C{k:.3f},{-0.75 * b:.3f} {0.9 * k:.3f},{-b:.3f} {0.56 * k:.3f},{-b:.3f} "
             f"C{0.34 * k:.3f},{-b:.3f} {0.2 * k:.3f},{-0.8 * b:.3f} 0,{-0.42 * b:.3f} "
             f"C{-0.2 * k:.3f},{-0.8 * b:.3f} {-0.34 * k:.3f},{-b:.3f} {-0.56 * k:.3f},{-b:.3f} "
             f"C{-0.9 * k:.3f},{-b:.3f} {-k:.3f},{-0.75 * b:.3f} {-k:.3f},{-0.2 * b:.3f} "
             f"C{-k:.3f},{0.45 * b:.3f} {-0.6 * k:.3f},{0.95 * b:.3f} 0,{b:.3f} Z")
        return f'<path d="{d}" fill="#fff" {place}/>'
    if kind == "drop":       # teardrop, point up before rotation
        d = (f"M0,{1.9 * k:.3f} C{0.55 * k:.3f},{0.9 * k:.3f} {k:.3f},{0.1 * k:.3f} {k:.3f},{-0.55 * k:.3f} "
             f"A{k:.3f},{k:.3f} 0 0 0 {-k:.3f},{-0.55 * k:.3f} "
             f"C{-k:.3f},{0.1 * k:.3f} {-0.55 * k:.3f},{0.9 * k:.3f} 0,{1.9 * k:.3f} Z")
        return f'<path d="{d}" fill="#fff" {place}/>'
    if kind == "candle":     # body with a flame above; (s, h) is the foot of the candle
        body = (f'<rect x="{s - 0.85 * k:.3f}" y="{h:.3f}" width="{1.7 * k:.3f}" height="{3.9 * k:.3f}" '
                f'rx="0.35" fill="#fff"/>')
        return body + cutout_svg("drop", s, h + 6.0 * k, 0.8 * k, 0)
    raise ValueError(kind)


# ---- the big fir ------------------------------------------------------------

def leg_fringe(side: int):
    """Short needle tufts down the outside of one leg, in an uneven long / short rhythm."""
    rng = np.random.default_rng(FRINGE_SEED[side])
    tufts, h, i = [], FRINGE_TOP, int(rng.integers(0, len(FRINGE_CYCLE)))
    while h > 2.0:
        reach = 0.6 + (MAX_S - LEG_OUTER) * FRINGE_CYCLE[i % len(FRINGE_CYCLE)] * rng.uniform(0.92, 1.0)
        tufts.append(tuft(side * (LEG_OUTER - 0.6), h, rng.uniform(30.0, 46.0), reach, rng.uniform(2.0, 2.4), side))
        h -= rng.uniform(3.0, 3.9)
        i += 1
    return tufts


def tree_silhouette_svg() -> str:
    """The whole fir before the window is cut: spire, traced boughs, legs with their fringe."""
    half = SPIRE + OUTLINE + [(-LEG_OUTER, LEG_TOP), (-LEG_OUTER, -2.0), (0.0, -2.0)]
    parts = [path(half), path(mirrored(half)),
             f'<rect x="-0.7" y="-2" width="1.4" height="{TIP_H - 1.0:.3f}" fill="#fff"/>']     # no seam on the axis
    for side in (1, -1):
        parts += [path(t) for t in leg_fringe(side)]
    return "".join(parts)


def window_points():
    """Right half of the opening, apex first: pointed arch, round belly, rounded toe."""
    a, wide, apex, low, end = WIN_HALF_W, WIN_WIDE_H, WIN_APEX_H, WIN_BOTTOM_H, FOOT_END_S
    arch = PchipInterpolator(*zip(*WIN_ARCH))             # smooth, and never wider than its samples
    pts = [(float(arch(h)), float(h)) for h in np.linspace(apex, wide, 48)]
    tau_end = math.acos((end + TOE_ROUND) / a)            # belly: ellipse arc down to the toe
    for i in range(1, 25):
        tau = tau_end * i / 24
        pts.append((a * math.cos(tau), wide - (wide - low) * math.sin(tau)))
    corner_h = wide - (wide - low) * math.sin(math.acos(end / a))
    pts += bezier([pts[-1], (end, corner_h), (end, corner_h - 2 * TOE_ROUND)], 8)[1:]   # toe corner
    pts.append((end, -3.0))
    return pts


def window_svg() -> str:
    right = window_points()
    return path(right + mirrored(right)[::-1])


def bow_tail(side: int):
    """One ribbon tail as a polygon: leaves the knot sideways, lifts toward its end, ends in a slanted cut."""
    kx, ky = KNOT
    line = bezier([(1.0, -0.5), (3.4, -1.3), (6.0, -1.0), (8.2, 0.6)], 16)
    upper, lower = [], []
    for i, (x, y) in enumerate(line):
        (x0, y0), (x1, y1) = line[max(i - 1, 0)], line[min(i + 1, len(line) - 1)]
        norm = math.hypot(x1 - x0, y1 - y0)
        tx, ty = (x1 - x0) / norm, (y1 - y0) / norm
        half = 0.62 + 0.25 * i / (len(line) - 1)                 # flares a little toward the end
        cut = 0.8 if i == len(line) - 1 else 0.0                 # slanted end: upper edge runs on
        upper.append((x - ty * half + tx * cut, y + tx * half + ty * cut))
        lower.append((x + ty * half, y - tx * half))
    return [(kx + side * x * BOW_SCALE, ky + y * BOW_SCALE) for x, y in upper + lower[::-1]]


def island_svg() -> str:
    """Ribbon panel with the bow on top: two ring loops, a knot and two tails flying sideways."""
    kx, ky = KNOT
    w, (h0, h1) = PANEL_HALF_W, PANEL_H
    parts = [
        f'<rect x="{-w}" y="{h0}" width="{2 * w}" height="{h1 - h0}" rx="0.5" fill="#fff"/>',
        f'<rect x="{kx - 1.6}" y="{h1 - 1.0}" width="3.2" height="{ky - h1 + 1.0}" fill="#fff"/>',
        f'<ellipse cx="{kx}" cy="{ky}" rx="1.8" ry="1.5" fill="#fff"/>',
    ]
    for side in (1, -1):
        loop = (bezier([(0.3, 0.7), (2.6, 2.0), (7.7, 3.4), (7.5, 5.6)], 12)
                + bezier([(7.5, 5.6), (7.3, 7.4), (4.9, 7.5), (3.3, 5.7)], 10)[1:]
                + bezier([(3.3, 5.7), (2.2, 4.4), (1.1, 2.4), (0.3, 0.7)], 10)[1:])
        d = "M" + " L".join(f"{kx + side * x * BOW_SCALE:.3f},{ky + y * BOW_SCALE:.3f}" for x, y in loop)
        parts.append(f'<path d="{d}" fill="none" stroke="#fff" stroke-width="{LOOP_WIDTH}" stroke-linejoin="round"/>')
        parts.append(path(bow_tail(side)))
    return "".join(parts)


def check_cutouts(body: np.ndarray, holes: np.ndarray, hi: SliceCanvas, expected: int, axis_clear: float,
                  margin: float = 1.0) -> list:
    """Cut-outs must sit well inside the body, apart from each other and off the slot axis."""
    problems = []

    def where(mask):
        ys, xs = np.nonzero(mask)
        s = (xs.mean() - hi.anchor_px[0]) / hi.px_per_mm
        h = (hi.anchor_px[1] - ys.mean()) / hi.px_per_mm
        return f"near s={s:.1f}, h={h:.1f}"

    labels, n = ndi.label(holes & ~erode(body, _radius_px(hi, margin)))
    for i in range(1, n + 1):
        problems.append(f"cut-out within {margin} mm of the outline {where(labels == i)}")
    count = ndi.label(dilate(holes, _radius_px(hi, 0.4)))[1]
    if count != expected:
        problems.append(f"cut-outs closer than 0.8 mm to each other: {count} groups, expected {expected}")
    ax = hi.anchor_px[0]
    r = int(_radius_px(hi, axis_clear))
    on_axis = np.zeros_like(holes)
    on_axis[:, int(ax) - r:int(ax) + r + 1] = holes[:, int(ax) - r:int(ax) + r + 1]
    if on_axis.any():
        problems.append(f"cut-out on the slot axis {where(on_axis)}")
    return problems


def check_slots(tree: np.ndarray, hi: SliceCanvas) -> list:
    """The fir must stay inside the fence and be solid on the axis where its twin slots through it."""
    problems = []
    centre = int(hi.anchor_px[0])
    reach = int(_radius_px(hi, MAX_S + 0.1))
    if tree[:, :centre - reach].any() or tree[:, centre + reach:].any():
        problems.append(f"paper beyond |s| = {MAX_S + 0.1:.1f} mm")
    r = int(_radius_px(hi, AXIS_CLEAR))
    top, bottom = (int(round(hi.mm_to_px(0.0, h)[1])) for h in (SPIRE[-1][1] - 0.4, WIN_APEX_H + 0.2))
    if not tree[top:bottom, centre - r:centre + r].all():
        problems.append(f"axis not solid for |s| < {AXIS_CLEAR} mm between the window and the spire")
    return problems


def count_shapes(cutouts) -> int:
    return sum(2 if c[0] == "candle" else 1 for c in cutouts)


def build_tree():
    """Returns (rgba, canvas) for the big fir with its ribbon-and-bow island."""
    canvas = SliceCanvas.for_texture("tree")
    hi = hires(canvas)
    body = above_base(draw_mask(hi, tree_silhouette_svg()) & ~draw_mask(hi, window_svg()), hi)
    body = above_base(close_gaps(open_paper(body, hi, TIP_MM), hi), hi)
    holes = draw_mask(hi, "".join(cutout_svg(*c) for c in CUTOUTS))
    problems = check_cutouts(body, holes, hi, count_shapes(CUTOUTS), AXIS_CLEAR)
    tree = open_paper(body & ~holes, hi, TIP_MM)

    island = close_gaps(open_paper(draw_mask(hi, island_svg()), hi), hi)
    if (tree & dilate(island, _radius_px(hi, ISLAND_GAP_MM))).any():
        problems.append(f"island closer than {ISLAND_GAP_MM} mm to the tree")
    problems += check_slots(tree, hi)
    if problems:
        raise ValueError("tree: " + "; ".join(problems))

    rgba = compose([(coverage(tree), TREE_GREEN), (coverage(island), RIBBON_GREEN)], seed=11)
    return rgba, canvas


# ---- the small fir ----------------------------------------------------------

def small_fir_svg(rng) -> str:
    """A little fir in the big one's style: slim body, upswept tufts long and short, a stub of trunk."""
    right = [(c, h) for h, c in SMALL_CORE]
    parts = [path([(0.0, SMALL_TIP_H)] + right + mirrored(right)[::-1])]
    for side in (1, -1):
        for root_h, tip_s, angle in SMALL_TUFTS:
            root_h += rng.uniform(-0.3, 0.3)
            root = interp(SMALL_CORE, root_h) - 0.5
            reach = min(tip_s * rng.uniform(0.94, 1.0), SMALL_MAX_S) - root
            parts.append(path(tuft(side * root, root_h, angle + rng.uniform(-4.0, 4.0), reach, SMALL_TUFT_W, side)))
    return "".join(parts)


def build_tree_small():
    """Returns (rgba, canvas) for the little fir. It has no cut-outs: the body is only a few mm wide."""
    canvas = SliceCanvas.for_texture("tree_small")
    hi = hires(canvas)
    rng = np.random.default_rng(SMALL_SEED)
    body = above_base(close_gaps(open_paper(draw_mask(hi, small_fir_svg(rng)), hi, TIP_MM), hi), hi)
    centre, r = int(hi.anchor_px[0]), int(_radius_px(hi, SMALL_AXIS_CLEAR))
    top = int(round(hi.mm_to_px(0.0, SMALL_CORE[0][0] - 1.0)[1]))
    if not body[top:int(hi.anchor_px[1]), centre - r:centre + r].all():
        raise ValueError("tree_small: the axis is not solid where the twin slice crosses")
    return compose([(coverage(body), TREE_GREEN)], seed=12), canvas


def main() -> None:
    for name, build, pieces in (("tree", build_tree, 2), ("tree_small", build_tree_small, 1)):
        rgba, canvas = build()
        found = component_count(rgba)
        if found != pieces:
            raise ValueError(f"{name}: {found} separate pieces of paper, expected {pieces}")
        scale = PRINT_SCALE if name == "tree" else 1.0
        save_slice(name, rgba, canvas.px_per_mm / scale, canvas.anchor_px)
        print(f"  {name}: {rgba.shape[1]}x{rgba.shape[0]} px, lint {lint_thin_features(rgba, canvas.px_per_mm)}")
