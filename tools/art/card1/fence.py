"""Yellow garland ("fence") and orange-gold base band ("band") for card1.

Drawn from the reference photos, not from imagination: the half-closed photo
shows one garland slice almost face-on, and a camera fitted to the angled
photo (knit disc + fold line) gave its real size. What the photos show:

  * a narrow tower in the middle of each side (s = 0), where a tree slice
    passes through it, topped by a PAIR OF BELLS splayed left and right;
  * four garlands fanning from the tower to each corner: a heavy top swag from
    under the bell, a straighter second line carrying a star, a sagging third
    line with a bauble resting on it, and the bottom rail with a strut and a
    drop-shaped bead;
  * at each corner (s = +-M, where the next side crosses) the garlands are
    gathered into a short vertical strip that hangs down like a tassel.

The garland floats: tassel tips about 19 mm above the page, bell tops about
60 mm. It has to. Its corners overhang the smaller square by which the
sculpture is glued to the card, and anything lower there would be crushed
against the page as the card closes (lib.alpha.lint_chamfer checks this).
Heights are millimetres above the page.

The band is that smaller square: four identical strips standing on the page
inside the garland and crossing at s = +-ATTACH_M, pierced with stars, dots
and slits, with snowflake sprays along the top edge. A tree slice crosses
each strip at its middle.

Run with:  python3 tools/build_assets.py fence
"""
import math

import numpy as np
from scipy import ndimage as ndi

from lib.alpha import lint_chamfer, lint_thin_features, save_slice
from lib.paths import geometry
from lib.svgraster import SliceCanvas, downsample_rgba

# ---- colours (albedo) --------------------------------------------------------
YELLOW = (0xF2, 0xD2, 0x1C)
GOLD = (0xE3, 0xA1, 0x26)

# ---- placement ---------------------------------------------------------------
M = 26.5                              # half-side of the garland square: the next side crosses here
ATTACH_M = geometry()["lattice"]["m"]  # half-side of the band square, glued to the card at its corners

# ---- canvas and raster settings ----------------------------------------------
S_HALF = 30.0              # garland canvas half-width (paper reaches +-28.25)
H_MIN, H_MAX = 17.0, 61.0  # the garland hangs between 19 and 60.3 mm
PX_PER_MM = 12
PAD_PX = 10
SS = 4                     # masks are drawn this many times oversize
MIN_GAP_MM = 0.78          # narrower gaps are filled   (lint limit is 0.7)
MIN_PAPER_MM = 0.84        # narrower paper is removed
GRAIN = 0.007              # paper grain, sigma as a fraction of luminance
GRAIN_CLIP = 0.018         # hard limit
SEED = 26

# ---- garland, right half, real heights (s = distance from the tower axis) ----
STRIP = (M - 1.7, M + 1.7)          # corner strip ("tassel"), s range
STRIP_TOP = 37.0
STRIP_TIP = (20.6, 19.0)            # bottom edge: inner end, outer end (cut on a slant)
TOP_SWAG = [(25.0, 35.0), (21.7, 35.8), (17.5, 37.2), (12.75, 39.5), (8.9, 42.4), (5.8, 45.5), (3.3, 49.0), (2.0, 50.5)]
LINE_2 = [(25.0, 33.4), (19.2, 34.35), (13.3, 35.5), (7.7, 36.1), (4.0, 37.2), (1.6, 38.9)]
LINE_3 = [(25.0, 32.5), (18.3, 30.9), (13.6, 28.95), (8.1, 28.2), (2.6, 29.2), (1.7, 29.6)]
RAIL_RISE = [(25.0, 31.2), (21.9, 27.5), (18.9, 25.3)]     # rail's outer end, curving up to the strip
RAIL = [(18.6, 24.4), (10.0, 23.3), (3.0, 22.75), (0.0, 22.7)]   # level at the tower, climbing toward the corner
STRUT = [(17.7, 24.3), (17.7, 30.6)]
BEAD = [(18.0, 26.9), (19.4, 24.9), (17.9, 22.3), (16.9, 24.7)]   # drop on the strut; its point hangs below the rail
WIDTH = {"top_swag": 1.5, "line_2": 0.95, "line_3": 1.1, "rail": 1.3, "strut": 1.0}
# The star stands on line 2, clear of the top swag (on the card it sits 2.5 mm further out and touches both).
STAR = (10.0, 37.5, 1.85, 0.8, 84.0)    # s, h, outer radius, inner radius, spin in degrees
BAUBLE = (7.3, 31.75, 2.5, 2.25)    # s, h, half-width, half-height
TOWER_BAR = [(1.3, 22.6), (2.4, 22.6), (1.75, 46.0), (0.65, 46.0)]
TOWER_HEAD = [(0.0, 45.4), (1.8, 45.4), (2.6, 48.3), (4.6, 49.6), (4.6, 52.5), (3.3, 56.0), (2.3, 59.0), (0.35, 57.9), (0.0, 57.9)]
BELL_CROWN = (3.0, 59.6)            # top of the right-hand bell
BELL_TILT_DEG = 36.0                # mouth swings outward by this much from straight down
BELL_PROFILE = [(0.0, 0.4), (1.4, -0.25), (2.0, -1.8), (2.15, -3.6), (2.55, -5.5), (3.05, -7.25), (3.6, -8.5), (4.4, -9.4)]
BELL_RIM_DEPTH = 2.0                # how far the rim's ellipse bulges past the lip line
# Bell-local: the lens-shaped mouth hole (half-length, bulge toward the rim, bulge toward the crown, centre line)
# and the clapper, a ball on a stub standing into it (x, y, radius, stub length).
BELL_MOUTH = (3.35, 1.05, 1.15, -9.45)
BELL_CLAPPER = (-0.9, -8.9, 0.6, 1.0)
BELL_SLIT = (2.9, 53.0, 3.2, 0.85)  # s, h, length, width: the cut that parts the two bells

# ---- gold band ------------------------------------------------------------------
BAND_TOP = 8.0                      # a broad, mostly solid strip, as on the card
BAND_TAB = 1.5                      # each strip runs this far past the crossing
BAND_HALF = ATTACH_M + BAND_TAB
BAND_FOOT_CUT = 1.6                 # outer foot cut away past the crossing (fold clearance needs BAND_TAB / sqrt 2)
BAND_H_MAX = 14.0
FAN_S = (0.0, 8.0, 16.0)            # half-snowflake sprays along the top edge
FAN_BASE_H = 7.8
FAN_PETALS = [(5.0, 5.4), (47.0, 5.2), (90.0, 4.6), (133.0, 5.2), (175.0, 5.4)]   # angle, length
FAN_PETAL_HALF_W = 0.62
# Cut-outs, right half: (kind, s, h). The row is mirrored about s = 0, which
# stays solid because a tree slice crosses there.
BAND_HOLES = [("dot", 2.9, 4.4), ("slit", 5.0, 4.1), ("star", 7.6, 4.0), ("flake", 11.2, 4.1),
              ("tri", 14.5, 3.9), ("dot", 17.6, 3.6)]


# ---- small geometry helpers ----------------------------------------------------
def smooth(points, per_span: int = 14) -> np.ndarray:
    """Catmull-Rom curve through the points, sampled as a polyline."""
    p = np.asarray(points, float)
    if len(p) < 3:
        return p
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0.0, 1.0, per_span, endpoint=False)[:, None]
    out = []
    for i in range(len(p) - 1):
        a, b, c, d = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    out.append(p[-1:])
    return np.vstack(out)


def arc(cx, cy, rx, ry, deg0, deg1, n: int = 28) -> np.ndarray:
    t = np.radians(np.linspace(deg0, deg1, n))
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], axis=1)


def rotate(points, deg) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.asarray(points, float) @ np.array([[c, s], [-s, c]])


def star_points(cx, cy, outer, inner, spin_deg: float = 90.0) -> np.ndarray:
    t = np.radians(spin_deg + 36.0 * np.arange(10))
    r = np.where(np.arange(10) % 2 == 0, outer, inner)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def _d(points) -> str:
    return "M" + " L".join(f"{x:.3f},{y:.3f}" for x, y in np.asarray(points, float))


def fill(points) -> str:
    return f'<path d="{_d(points)}Z" fill="#fff"/>'


def stroke(points, width) -> str:
    return (f'<path d="{_d(points)}" fill="none" stroke="#fff" stroke-width="{width}" '
            'stroke-linecap="round" stroke-linejoin="round"/>')


def disc(cx, cy, r) -> str:
    return f'<circle cx="{cx:.3f}" cy="{cy:.3f}" r="{r}" fill="#fff"/>'


def both_sides(svg: str) -> str:
    return svg + f'<g transform="scale(-1,1)">{svg}</g>'


# ---- the garland ----------------------------------------------------------------
def bell_parts():
    """(paper, cut-outs, clapper) of the right-hand bell, in real heights.

    The bell is drawn hanging straight down from its crown at the origin, then
    swung outward by BELL_TILT_DEG. Its mouth is a narrow lens-shaped hole, as
    on the card, with the clapper standing into it from the crown side.
    """
    side = smooth(BELL_PROFILE)
    lip_x, lip_y = BELL_PROFILE[-1]
    rim = arc(0.0, lip_y, lip_x, BELL_RIM_DEPTH, 0.0, -180.0)
    outline = np.vstack([side, rim, side[::-1] * [-1.0, 1.0]])
    half_w, far, near, line = BELL_MOUTH
    mouth = np.vstack([arc(0.0, line, half_w, far, 0.0, -180.0), arc(0.0, line, half_w, -near, -180.0, 0.0)])
    cx, cy, cr, stem = BELL_CLAPPER
    clapper = arc(cx, cy, cr, cr, 0.0, 360.0)
    stub = [(cx - 0.5, cy), (cx + 0.5, cy), (cx + 0.5, cy + stem), (cx - 0.5, cy + stem)]
    place = lambda pts: rotate(pts, BELL_TILT_DEG) + BELL_CROWN  # noqa: E731
    slit_s, slit_h, slit_len, slit_w = BELL_SLIT
    half = 0.5 * np.array([slit_w, slit_len])
    slit = rotate([(-half[0], -half[1]), (half[0], -half[1]), (half[0], half[1]), (-half[0], half[1])], BELL_TILT_DEG)
    return fill(place(outline)), fill(place(mouth)) + fill(slit + (slit_s, slit_h)), fill(place(clapper)) + fill(place(stub))


def garland_half() -> dict:
    """Layers of the right half of the garland, in real heights.

    paper: solid shapes; cuts: holes punched in them; keep: paper restored
    inside a hole; stars: sharp points added after the thin-feature clean-up.
    """
    bell, bell_cuts, clapper = bell_parts()
    s0, s1 = STRIP
    strip = [(s0, STRIP_TIP[0]), (s1, STRIP_TIP[1]), (s1, STRIP_TOP), (s0, STRIP_TOP)]
    bs, bh, bw, bt = BAUBLE
    bauble = np.vstack([arc(bs, bh, bw, bt, -62.0, 242.0), [(bs, bh - bt - 0.95)]])
    cap = [(bs - 0.8, bh + bt - 0.25), (bs + 0.8, bh + bt - 0.25), (bs + 0.8, bh + bt + 0.7), (bs - 0.8, bh + bt + 0.7)]
    paper = "".join([
        fill(strip),
        stroke(smooth(TOP_SWAG), WIDTH["top_swag"]),
        stroke(smooth(LINE_2), WIDTH["line_2"]),
        stroke(smooth(LINE_3), WIDTH["line_3"]),
        stroke(smooth(RAIL_RISE), WIDTH["line_3"]),
        stroke(smooth(RAIL), WIDTH["rail"]),
        stroke(STRUT, WIDTH["strut"]),
        fill(smooth(BEAD + BEAD[:1], 8)),
        fill(bauble),
        fill(cap),
        stroke([(bs, bh + bt), (bs - 0.1, bh + bt + 2.0)], 1.0),              # the bauble hangs from line 2
        fill(TOWER_BAR),
        fill(TOWER_HEAD),
        bell,
    ])
    stripe = rotate([(-1.15, -0.4), (1.15, -0.4), (1.15, 0.4), (-1.15, 0.4)], -18.0) + (bs, bh)
    return {
        "paper": paper,
        "cuts": bell_cuts + fill(stripe),
        "keep": clapper,
        "stars": fill(star_points(*STAR)),
    }


# ---- the gold band ----------------------------------------------------------------
def fan(s) -> str:
    """Half-snowflake spray of leaf-shaped petals standing on the band's top edge."""
    t = np.linspace(0.0, 1.0, 24)
    petals = []
    for deg, length in FAN_PETALS:
        edge = np.stack([length * t, FAN_PETAL_HALF_W * np.sin(np.pi * t) ** 0.8], axis=1)
        leaf = np.vstack([edge, edge[::-1] * [1.0, -1.0]])
        petals.append(fill(rotate(leaf, deg) + (s, FAN_BASE_H)))
    return "".join(petals)


def band_hole(kind, s, h) -> str:
    if kind == "dot":
        return disc(s, h, 0.62)
    if kind == "star":
        return fill(star_points(s, h, 1.35, 0.6, 90.0 + (14.0 if s > 10.0 else -10.0)))
    if kind == "tri":
        return fill([(s - 1.1, h - 0.85), (s + 1.1, h - 0.85), (s, h + 1.05)])
    bar = np.array([(-0.4, -1.15), (0.4, -1.15), (0.4, 1.15), (-0.4, 1.15)])
    if kind == "slit":
        return fill(rotate(bar, 8.0) + (s, h))
    if kind == "flake":
        return "".join(fill(rotate(bar * [1.0, 1.2], deg) + (s, h)) for deg in (0.0, 60.0, 120.0))
    raise ValueError(kind)


def band_parts() -> dict:
    """Layers of one band strip (both halves): paper, cuts, and star holes kept sharp."""
    body = fill([(-ATTACH_M, 0.0), (ATTACH_M, 0.0), (BAND_HALF, BAND_FOOT_CUT), (BAND_HALF, BAND_TOP),
                 (-BAND_HALF, BAND_TOP), (-BAND_HALF, BAND_FOOT_CUT)])
    fans = "".join(fan(s) for s in FAN_S) + "".join(fan(-s) for s in FAN_S if s)
    holes = {False: "", True: ""}
    for kind, s, h in BAND_HOLES:
        hole = band_hole(kind, s, h)
        holes[kind == "star"] += hole + (f'<g transform="scale(-1,1)">{hole}</g>' if s else "")
    return {"paper": body + fans, "cuts": holes[False], "stars": holes[True]}


# ---- raster ---------------------------------------------------------------------
def _grow(mask, r):
    return ndi.distance_transform_edt(~mask) <= r


def _shrink(mask, r):
    return ndi.distance_transform_edt(mask) > r


def fill_gaps(mask, px_per_mm):
    """Close every gap narrower than MIN_GAP_MM."""
    r = 0.5 * MIN_GAP_MM * px_per_mm
    return _shrink(_grow(mask, r), r)


def drop_slivers(mask, px_per_mm):
    """Remove paper narrower than MIN_PAPER_MM (this also rounds points, as a laser kerf does)."""
    r = 0.5 * MIN_PAPER_MM * px_per_mm
    return _grow(_shrink(mask, r), r)


def _canvas(s_half, h_min, h_max) -> SliceCanvas:
    return SliceCanvas(-s_half, s_half, h_max, h_min, px_per_mm=PX_PER_MM * SS, pad_px=PAD_PX * SS, supersample=1)


def _mask(hi: SliceCanvas, body: str) -> np.ndarray:
    return hi.render(body)[..., 3] >= 128


def _finish(name: str, solid: np.ndarray, colour, hi: SliceCanvas, seed: int):
    """One piece of flat-coloured card: (rgba, px_per_mm, anchor_px)."""
    pieces = ndi.label(solid)[1]
    if pieces != 1:
        raise RuntimeError(f"{name}: the slice is in {pieces} separate pieces; every part must stay attached")
    rgba = np.zeros(solid.shape + (4,), np.uint8)
    rgba[solid, :3] = colour
    rgba[..., 3] = np.where(solid, 255, 0)
    rgba = downsample_rgba(rgba, SS)
    grain = np.clip(np.random.default_rng(seed).normal(0.0, GRAIN, rgba.shape[:2]), -GRAIN_CLIP, GRAIN_CLIP)
    rgba[..., :3] = np.clip(rgba[..., :3] * (1.0 + grain[..., None]), 0, 255).round().astype(np.uint8)
    return rgba, PX_PER_MM, (hi.anchor_px[0] / SS, hi.anchor_px[1] / SS)


def build_fence():
    """(rgba, px_per_mm, anchor_px) for one side of the garland."""
    hi = _canvas(S_HALF, H_MIN, H_MAX)
    k = hi.px_per_mm
    garland = garland_half()
    layer = lambda key: _mask(hi, both_sides(garland[key]))  # noqa: E731
    yellow = (layer("paper") & ~layer("cuts")) | layer("keep")
    yellow = drop_slivers(fill_gaps(yellow, k), k)
    yellow = fill_gaps(yellow | layer("stars"), k)
    return _finish("fence", yellow, YELLOW, hi, SEED)


def build_band():
    """(rgba, px_per_mm, anchor_px) for one strip of the base band."""
    hi = _canvas(BAND_HALF + 1.0, 0.0, BAND_H_MAX)
    k = hi.px_per_mm
    band = band_parts()
    gold = drop_slivers(fill_gaps(_mask(hi, band["paper"]) & ~_mask(hi, band["cuts"]), k), k)
    gold &= ~_mask(hi, band["stars"])
    return _finish("band", gold, GOLD, hi, SEED + 1)


def main() -> None:
    # Fold clearance bites beyond the glued square. On the band that is past
    # its own crossings; on the garland, which stands M out from the centre,
    # it starts 2 * ATTACH_M - M from the tower.
    for name, build, clear_from in (("fence", build_fence, 2 * ATTACH_M - M), ("band", build_band, ATTACH_M)):
        rgba, px_per_mm, anchor = build()
        chamfer = lint_chamfer(rgba, px_per_mm, anchor, clear_from)
        if chamfer:
            raise RuntimeError(f"{name}: paper below the fold-clearance line: " + "; ".join(chamfer))
        thin = lint_thin_features(rgba, px_per_mm)
        print(f"  {name}: {rgba.shape[1]}x{rgba.shape[0]} px, fold clearance ok, {thin}")
        if max(thin.values()) > 2.0:
            raise RuntimeError(f"{name}: too much fine detail for the renderer: {thin}")
        save_slice(name, rgba, px_per_mm, anchor)
