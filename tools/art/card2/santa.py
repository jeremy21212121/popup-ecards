"""Santa for card2 (texture "santa"): a flat printed cartoon, die-cut with a cream margin.

Drawn as vector art in slice millimetres (s to the right, h up from the page)
and traced from the open-card photo after rectifying the plane he stands in,
so pose and proportions follow the real piece: tall red hat whose tip folds
over to a pompom on his right, closed smiling eyes, big salmon nose, a beard
down to the belt, his right arm raised in a wave, the other hanging, a fringed
scarf end flying out under the raised arm, gold buckle, fur hem, thin legs and
dark boots.

He is drawn as he appears from the back of the card (photos 160733/160745);
the engine mirrors him with flipS.

The real figure is nearly as wide as it is tall once the arms are counted
(about 0.88 : 1), which is wider than the nominal canvas in card2.json, so the
canvas is widened here to NEED_S. The size on the card comes from the manifest
fragment, not from the nominal bounds.

This module also holds the helpers shared with deer.py: smooth paths, fur
"clouds", and die_cut(), which adds the paper margin round the printed art.

Run with:  python3 tools/build_assets.py --card card2 santa
"""
import math
import os

import numpy as np
from scipy import ndimage as ndi

from lib.alpha import lint_thin_features, preview, save_slice
from lib.paths import geometry
from lib.svgraster import SliceCanvas, render_svg

# ---- paper ---------------------------------------------------------------------
PAPER = "#F7F1E1"          # the unprinted card showing as a margin round the print
MARGIN_MM = 0.65           # width of that margin
CLOSE_MM = 0.4             # gaps narrower than twice this are left as paper (a die cannot cut them)
MIN_HOLE_MM2 = 1.5         # enclosed holes smaller than this are left as paper too
SS = 3                     # oversampling of the raster work

# ---- shared drawing helpers ------------------------------------------------------


def fmt(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


def smooth(points, closed: bool = True) -> str:
    """SVG path data for a Catmull-Rom curve through `points`.

    A point is (x, y) or (x, y, "c"); "c" marks a sharp corner.
    """
    pts = [(p[0], p[1]) for p in points]
    corner = [len(p) > 2 for p in points]
    n = len(pts)
    out = [f"M{fmt(pts[0][0])},{fmt(pts[0][1])}"]
    for i in range(n if closed else n - 1):
        p0, p1, p2, p3 = (pts[(i + j - 1) % n] if closed else pts[min(max(i + j - 1, 0), n - 1)] for j in range(4))
        c1 = p1 if corner[i] else (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = p2 if corner[(i + 1) % n] else (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        out.append(f"C{fmt(c1[0])},{fmt(c1[1])} {fmt(c2[0])},{fmt(c2[1])} {fmt(p2[0])},{fmt(p2[1])}")
    return " ".join(out) + ("Z" if closed else "")


def path(points, fill: str, closed: bool = True, extra: str = "") -> str:
    return f'<path d="{smooth(points, closed)}" fill="{fill}" {extra}/>'


def poly(points, fill: str, extra: str = "") -> str:
    return f'<polygon points="{" ".join(f"{fmt(x)},{fmt(y)}" for x, y in points)}" fill="{fill}" {extra}/>'


def line(points, colour: str, width: float, extra: str = "") -> str:
    """A smooth open stroke with round ends."""
    return (f'<path d="{smooth(points, closed=False)}" fill="none" stroke="{colour}" stroke-width="{fmt(width)}" '
            f'stroke-linecap="round" stroke-linejoin="round" {extra}/>')


def ellipse(cx, cy, rx, ry, fill: str, turn: float = 0.0) -> str:
    """`turn` is in degrees, anticlockwise as seen on the card."""
    t = f' transform="rotate({fmt(turn)} {fmt(cx)} {fmt(cy)})"' if turn else ""
    return f'<ellipse cx="{fmt(cx)}" cy="{fmt(cy)}" rx="{fmt(rx)}" ry="{fmt(ry)}" fill="{fill}"{t}/>'


def cloud(blobs, fill: str, shade: str = "", drop: float = 0.28) -> str:
    """Fur: overlapping discs (cx, cy, r) in one flat colour give a scalloped outline.

    `shade` adds a thin crescent of that colour under each lobe.
    """
    def discs(colour, dy):
        return "".join(f'<circle cx="{fmt(x)}" cy="{fmt(y - dy)}" r="{fmt(r)}" fill="{colour}"/>' for x, y, r in blobs)
    return (discs(shade, drop) if shade else "") + discs(fill, 0.0)


def clip(clip_id: str, shape_d: str) -> str:
    return f'<clipPath id="{clip_id}"><path d="{shape_d}"/></clipPath>'


# ---- die cutting -------------------------------------------------------------------


def widened_canvas(name: str, need_s=None) -> SliceCanvas:
    """The texture's nominal canvas, made wider if the figure needs more room."""
    b = geometry()["textures"][name]
    s_min, s_max = b["sMin"], b["sMax"]
    if need_s:
        s_min, s_max = min(s_min, need_s[0]), max(s_max, need_s[1])
    return SliceCanvas(s_min, s_max, b["hMax"], b.get("hMin", 0.0), b.get("pxPerMm", 12))


def hex_rgb(colour: str) -> np.ndarray:
    return np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


def die_cut(canvas: SliceCanvas, art: str, defs: str = "", bare: str = "", margin_mm: float = MARGIN_MM) -> np.ndarray:
    """Printed art -> one piece of paper: straight-alpha RGBA uint8 at the canvas size.

    `art` gets a margin of bare paper all round it; `bare` (optional) is drawn
    under it and used as it is, for parts too slender to carry a full margin.
    Nothing is left below the page (h < 0); slivers of gap and pinholes are
    closed; alpha is 255 inside and only antialiased on the outline.
    """
    k = canvas.px_per_mm * SS
    w, h = canvas.width_px * SS, canvas.height_px * SS
    top = render_svg(canvas.document(art, defs), w, h)
    paper = ndi.distance_transform_edt(top[..., 3] < 128) <= (margin_mm + CLOSE_MM) * k
    under = None
    if bare:
        under = render_svg(canvas.document(bare, defs), w, h)
        paper |= ndi.distance_transform_edt(under[..., 3] < 128) <= CLOSE_MM * k
    paper = ndi.distance_transform_edt(paper) > CLOSE_MM * k          # grow then shrink: closes thin gaps
    paper[int(round(canvas.anchor_px[1] * SS)):] = False               # nothing below the page

    holes = ndi.binary_fill_holes(paper) & ~paper
    labels, count = ndi.label(holes)
    if count:
        areas = ndi.sum(holes, labels, range(1, count + 1)) / (k * k)
        paper |= np.isin(labels, 1 + np.flatnonzero(areas < MIN_HOLE_MM2))

    rgb = np.empty((h, w, 3), np.float32)
    rgb[:] = hex_rgb(PAPER)
    for layer in (under, top):
        if layer is not None:
            a = layer[..., 3:4].astype(np.float32) / 255.0
            rgb = layer[..., :3] * a + rgb * (1.0 - a)
    alpha = paper.astype(np.float32)
    # Box-filter down in premultiplied space.
    pre = np.concatenate([rgb * alpha[..., None], alpha[..., None]], axis=-1)
    del rgb
    small = pre.reshape(canvas.height_px, SS, canvas.width_px, SS, 4).mean(axis=(1, 3))
    a = small[..., 3:4]
    out = np.concatenate([np.where(a > 0, small[..., :3] / np.maximum(a, 1e-6), 0.0), a * 255.0], axis=-1)
    return np.clip(out.round(), 0, 255).astype(np.uint8)


def check_and_save(name: str, rgba: np.ndarray, canvas: SliceCanvas) -> dict:
    """One piece, standing on the page, clear of the canvas edge; then save and report."""
    solid = rgba[..., 3] >= 128
    _, pieces = ndi.label(solid)
    if pieces != 1:
        raise ValueError(f"{name}: the figure must be one piece of paper, found {pieces}")
    if solid[0].any() or solid[:, 0].any() or solid[:, -1].any():
        raise ValueError(f"{name}: the figure runs off the canvas; widen it")
    partial = (rgba[..., 3] > 0) & (rgba[..., 3] < 255)
    inside = ndi.binary_erosion(solid, iterations=2)
    if (partial & inside).any():
        raise ValueError(f"{name}: translucent pixels inside the figure")
    fragment = save_slice(name, rgba, canvas.px_per_mm, canvas.anchor_px)
    p = fragment["paper"]
    floor = p["floor"]
    on_page = [floor["s0"] + i * floor["step"] for i, v in enumerate(floor["h"]) if v is not None and v <= 0.05]
    if not on_page:
        raise ValueError(f"{name}: the figure does not reach the page")
    lint = lint_thin_features(rgba, canvas.px_per_mm)
    print(f"  {name}: {rgba.shape[1]}x{rgba.shape[0]} px, paper s [{p['sMin']:.1f}, {p['sMax']:.1f}] "
          f"h [{p['hMin']:.1f}, {p['hMax']:.1f}] mm, on the page from s {min(on_page):.1f} to "
          f"{max(on_page) + floor['step']:.1f}, lint {lint}")
    out_dir = os.environ.get("ART_PREVIEW_DIR")       # scratch previews while drawing; never in the card
    if out_dir:
        preview(rgba, os.path.join(out_dir, f"{name}.png"), grid_mm=10, px_per_mm=canvas.px_per_mm,
                anchor_px=canvas.anchor_px)
    return fragment


# ---- Santa ---------------------------------------------------------------------------
NEED_S = (-31.0, 23.0)     # mm of canvas the figure needs (waving mitten to hanging mitten)
LIFT = 0.45                # the print stops this far above the page; paper margin fills the rest
SANTA_MARGIN_MM = 0.6      # keeps the bay between pompom, arm and beard open, as on the real piece

RED = "#C8302B"
RED_DARK = "#A32420"
RED_LINE = "#B92B26"
CRIMSON = "#B7283B"        # the scarf, a touch bluer than the coat
PINK_STRIPE = "#DE7783"
FUR = "#FDFCF8"
FUR_SHADE = "#E3E6EA"        # the faint grey under each tuft of fur
MOUSTACHE_LINE = "#CDD1D8"
BEARD_LINE = "#ECEEF1"
GOLD = "#F5AC33"
GOLD_BAND = "#EC982B"     # the band down the coat front, a little deeper than the buckle
GOLD_DARK = "#D2861B"
BLACK = "#2B2627"
MITTEN = "#3B3230"
SKIN = "#F9DDBE"
HAIR = "#EAC48E"
CHEEK = "#F2A79F"
NOSE = "#E8756B"
NOSE_SHADE = "#D9625B"
BROWN = "#4A2A1C"
MOUTH = "#BE352E"
TONGUE = "#F0938B"

HAT = [(4.4, 49.4), (3.2, 51.2), (1.7, 52.7), (0.0, 54.1), (-1.6, 55.3), (-3.5, 56.5), (-5.6, 57.2),
       (-8.0, 57.3), (-10.3, 56.6), (-12.0, 55.1), (-13.2, 53.3), (-14.0, 51.5), (-14.7, 49.5), (-15.2, 47.6),
       (-15.6, 46.0), (-16.0, 44.8), (-14.6, 45.4), (-13.9, 47.2), (-13.3, 49.0), (-12.5, 50.6),
       (-11.5, 51.9, "c"), (-11.6, 50.4), (-11.4, 49.0), (-10.6, 47.6), (-9.0, 46.0), (0.0, 45.5), (4.0, 46.0)]
BEARD = [(-9.8, 46.0), (-11.6, 44.0), (-12.5, 41.0), (-12.8, 37.8), (-12.3, 34.8), (-11.2, 33.0), (-9.8, 32.3),
         (-8.4, 32.6), (-7.4, 33.3, "c"), (-6.8, 31.2), (-5.4, 29.6), (-3.8, 29.1), (-2.1, 29.5), (-0.9, 30.7, "c"),
         (0.4, 29.4), (2.2, 28.9), (4.0, 29.5), (5.1, 30.8), (5.4, 32.2, "c"), (6.6, 31.6), (8.2, 31.9),
         (9.4, 33.4), (9.9, 36.0), (9.7, 39.0), (8.9, 42.0), (7.5, 44.5), (6.0, 46.5), (-8.0, 47.0)]
COAT = [(-9.0, 36.0), (-12.3, 34.5), (-12.6, 30.0), (-12.2, 24.0), (-11.9, 19.5), (-11.3, 17.4), (-9.6, 14.9),
        (-7.2, 13.3), (-5.0, 12.5), (-1.6, 12.0), (0.0, 11.6), (1.5, 12.0), (4.6, 12.5), (7.4, 13.5), (9.6, 15.2),
        (10.9, 17.3), (11.8, 20.0), (12.5, 23.5), (12.6, 27.2), (11.6, 30.5), (10.2, 33.5), (8.5, 36.0)]
SCARF_TAIL = [(-8.6, 33.6), (-11.2, 33.3), (-14.5, 32.5), (-17.6, 31.2), (-19.0, 30.2, "c"), (-17.9, 28.4),
              (-16.4, 26.6), (-15.3, 25.5, "c"), (-17.1, 24.6, "c"), (-16.7, 22.6), (-15.2, 20.8), (-13.2, 19.4),
              (-11.4, 18.7, "c"), (-9.2, 19.6), (-8.4, 22.0), (-8.2, 28.0)]
SCARF_LEFT = [(-12.6, 36.0), (-12.5, 32.8), (-10.8, 30.6), (-8.2, 29.2), (-5.2, 28.4), (-4.0, 29.5), (-4.0, 33.0),
              (-9.0, 36.0)]
SCARF_RIGHT = [(4.0, 33.0), (3.0, 29.2), (5.0, 28.9), (7.5, 29.9), (9.6, 31.6), (10.6, 33.8), (10.0, 36.5),
               (6.0, 36.0)]
ARM_DOWN = [(8.6, 35.2), (10.2, 33.8), (13.0, 31.6), (15.4, 29.6), (17.3, 27.3), (18.8, 24.6), (19.9, 22.4),
            (17.6, 21.2), (15.4, 22.0), (14.6, 24.0), (13.4, 26.2), (12.2, 28.2), (10.5, 30.5), (8.0, 33.0)]
FACE_HAIR = [(-7.6, 45.0), (-7.5, 43.5), (-6.7, 42.0), (-5.3, 40.7), (-3.2, 40.0), (-0.9, 39.65), (1.4, 39.9),
             (3.6, 40.4), (5.2, 41.2), (6.3, 42.5), (6.7, 44.0), (6.6, 47.0), (-7.5, 47.0)]
FACE_SKIN = [(-6.5, 45.0), (-6.4, 43.4), (-5.6, 42.0), (-4.2, 41.0), (-2.4, 40.5), (-0.9, 40.3), (1.0, 40.5),
             (2.8, 41.0), (4.2, 42.0), (4.8, 43.4), (4.9, 45.0), (4.8, 47.0), (-6.4, 47.0)]

# Fur trims: a row of discs for the body of the band, then smaller discs for the tufts along its edges.
BRIM = [(-9.2, 45.2, 1.5), (-7.8, 46.8, 1.9), (-5.9, 47.9, 2.1), (-3.8, 48.6, 2.3), (-1.5, 48.9, 2.4),
        (0.8, 48.6, 2.35), (2.9, 47.9, 2.25), (4.7, 46.9, 2.05), (6.0, 45.8, 1.75), (6.6, 45.0, 1.4),
        (-7.6, 47.9, 1.3), (-4.9, 49.6, 1.4), (-1.8, 50.2, 1.45), (1.5, 49.8, 1.45), (4.3, 48.4, 1.4),
        (6.5, 46.3, 1.25)]
HEM = [(-9.6, 19.1, 2.1), (-7.4, 19.0, 2.1), (-5.1, 18.9, 2.1), (-2.8, 18.8, 2.1), (-0.5, 18.8, 2.1),
       (1.8, 18.9, 2.1), (4.1, 19.1, 2.1), (6.4, 19.4, 2.1), (8.6, 20.0, 2.1), (10.6, 20.8, 2.1), (12.4, 21.6, 2.1),
       (-7.4, 20.2, 1.6), (-3.5, 20.0, 1.6), (0.4, 19.9, 1.6), (4.5, 20.2, 1.6), (8.1, 21.0, 1.6), (11.6, 22.2, 1.6),
       (-9.6, 18.1, 1.5), (-6.0, 17.8, 1.6), (-1.9, 17.7, 1.6), (2.2, 17.8, 1.6), (6.3, 18.2, 1.6), (10.2, 19.2, 1.6)]
POMPOM = [(-16.15, 44.95, 1.4)] + [(-16.15 + 0.8 * math.cos(a), 44.95 + 0.8 * math.sin(a), 1.05)
                                    for a in np.arange(0.3, 6.5, math.pi / 3)]
CUFF_UP = [(-24.9, 40.9, 1.55), (-25.2, 42.3, 1.5), (-24.0, 42.6, 1.9), (-22.7, 42.9, 1.4), (-23.1, 44.2, 1.6)]
CUFF_DOWN = [(16.1, 21.6, 1.45), (17.7, 21.4, 1.65), (19.3, 21.3, 1.5)]
BOOT_CUFF_L = [(-4.4, 5.5, 1.4), (-3.35, 5.65, 1.4), (-2.35, 5.5, 1.4)]
BOOT_CUFF_R = [(2.7, 5.5, 1.4), (3.75, 5.65, 1.4), (4.9, 5.5, 1.4)]


def santa_art():
    """Returns (svg, defs) for the printed Santa, in slice millimetres."""
    hat_d, beard_d, tail_d = smooth(HAT), smooth(BEARD), smooth(SCARF_TAIL)
    defs = (clip("hat", hat_d) + clip("beard", beard_d) + clip("tail", tail_d)
            + clip("scarfl", smooth(SCARF_LEFT)) + clip("scarfr", smooth(SCARF_RIGHT)))
    s = []

    # -- the waving arm (his right), behind everything
    s.append(ellipse(-27.0, 44.6, 2.5, 2.15, MITTEN, turn=-30))
    s.append(ellipse(-25.4, 46.3, 0.95, 1.2, MITTEN, turn=-35))                      # thumb
    s.append(poly([(-10.5, 36.55), (-21.6, 43.2), (-23.7, 40.2), (-10.5, 33.2)], RED))
    s.append(line([(-13.0, 35.2), (-22.0, 40.0)], RED_LINE, 0.22))
    s.append(cloud(CUFF_UP, FUR, FUR_SHADE))

    # -- hat: dome, folded tip, pompom
    s.append(path(HAT, RED))
    s.append(f'<g clip-path="url(#hat)" fill="none" stroke="{RED_LINE}" stroke-width="0.22">'
             + "".join(f'<circle cx="-2.5" cy="44.5" r="{fmt(r)}"/>' for r in (6.4, 7.7, 9.0, 10.3, 11.6, 12.9))
             + "</g>")
    s.append(path([(-8.9, 55.3), (-7.6, 56.5), (-5.0, 56.95), (-2.6, 56.1), (-0.9, 54.4, "c"), (-2.7, 54.9),
                   (-5.0, 55.4), (-7.3, 55.0)], FUR))                                    # snow on the crown
    s.append(path([(-10.9, 52.0, "c"), (-11.25, 50.6), (-11.1, 49.4), (-10.3, 48.6), (-9.4, 49.2), (-9.5, 50.6)],
                  FUR))                                                                    # white of the fold
    s.append(cloud(POMPOM, FUR, FUR_SHADE))

    # -- legs and boots
    s.append(poly([(-4.9, 13.2), (-1.6, 13.2), (-1.45, 6.0), (-5.2, 6.0)], RED))
    s.append(poly([(1.3, 13.2), (4.7, 13.2), (5.6, 6.0), (1.85, 6.0)], RED))
    s.append(f'<path d="M-1,0 L-8,0 Q-8.7,0 -8.3,0.75 L-5.9,4.3 L-1,4.3 Z" fill="{MITTEN}"/>')
    s.append(f'<path d="M1.5,0 L8.3,0 Q9,0 8.6,0.75 L6.0,4.3 L1.5,4.3 Z" fill="{MITTEN}"/>')
    s.append(cloud(BOOT_CUFF_L + BOOT_CUFF_R, FUR, FUR_SHADE))

    # -- coat
    s.append(path(COAT, RED))

    # -- hanging arm (his left), with the shadow between arm and body
    s.append(ellipse(18.6, 18.5, 2.6, 2.0, MITTEN, turn=-12))
    s.append(ellipse(16.2, 19.0, 1.0, 0.85, MITTEN))                                    # thumb
    s.append(path(ARM_DOWN, RED))
    s.append(cloud(CUFF_DOWN, FUR, FUR_SHADE))
    s.append(poly([(12.5, 27.6), (15.4, 22.2), (12.4, 22.2)], RED_DARK))
    s.append(line([(10.6, 30.3), (12.5, 27.6)], RED_DARK, 0.25))

    # -- belt, gold front band and buckle
    s.append(path([(-8.6, 25.0), (-4.0, 24.4), (0.0, 24.1), (4.0, 24.3), (8.0, 25.2), (12.65, 27.3, "c"),
                   (12.5, 22.5, "c"), (8.0, 20.5), (0.0, 19.8), (-8.6, 20.3, "c")], BLACK))
    s.append(f'<rect x="-3.9" y="25.3" width="5.9" height="3.6" rx="0.25" fill="{GOLD_BAND}"/>')
    s.append(line([(-1.0, 25.9), (-1.0, 28.5)], GOLD_DARK, 0.25))
    s.append(line([(-1.9, 27.4), (-0.1, 27.4)], GOLD_DARK, 0.22))
    s.append(f'<path d="M-5.05,20.3 L-4.65,25.0 Q-4.6,25.75 -3.85,25.75 L2.3,25.75 Q3.05,25.75 3.1,25.0 '
             f'L3.45,20.3 Z" fill="{GOLD}"/>')
    s.append(poly([(-3.55, 20.3), (-3.25, 24.25), (1.75, 24.25), (2.0, 20.3)], BLACK))

    # -- the scarf end flying out to his right: stripes, white patches, fringe
    s.append(f'<path d="{tail_d}" fill="{CRIMSON}"/>')
    s.append(f'<g clip-path="url(#tail)" fill="none" stroke="{PINK_STRIPE}" stroke-width="0.26">'
             + "".join(f'<path d="M{fmt(x)},34 L{fmt(x - 2.6)},18"/>' for x in (-16.1, -12.6, -9.7, -7.6))
             + "</g>")
    s.append(ellipse(-15.4, 30.3, 2.0, 1.05, FUR, turn=14))
    s.append(ellipse(-12.1, 25.2, 3.5, 1.7, FUR, turn=52))
    for edge in ([(-19.0, 30.2), (-17.9, 28.4), (-16.4, 26.6), (-15.3, 25.5)],
                 [(-17.1, 24.6), (-16.7, 22.6), (-15.2, 20.8), (-13.2, 19.4), (-11.6, 18.7)]):
        d = smooth(edge, closed=False)
        s.append(f'<path d="{d}" fill="none" stroke="{FUR}" stroke-width="1.0" stroke-linecap="round"/>')
        s.append(f'<path d="{d}" fill="none" stroke="{CRIMSON}" stroke-width="1.0" stroke-dasharray="0.22 0.5"/>')

    # -- fur hem over the belt
    s.append(cloud(HEM, FUR, FUR_SHADE))

    # -- scarf round the neck, showing below the beard
    for name, shape in (("scarfl", SCARF_LEFT), ("scarfr", SCARF_RIGHT)):
        s.append(path(shape, CRIMSON))
        s.append(f'<g clip-path="url(#{name})" fill="none" stroke="{PINK_STRIPE}" stroke-width="0.26">'
                 + "".join(f'<path d="M{fmt(x)},37 L{fmt(x - 1.6)},27"/>' for x in np.arange(-10.6, 12.5, 2.3))
                 + "</g>")
    s.append(poly([(-2.6, 31.4), (0.8, 31.4), (-0.9, 28.7)], RED_DARK))                 # the knot in the notch

    # -- beard, with its combed lines and the moustache
    s.append(f'<path d="{beard_d}" fill="{FUR}"/>')
    s.append(f'<g clip-path="url(#beard)" fill="none" stroke="{BEARD_LINE}" stroke-width="0.2">'
             + "".join(f'<path d="M{fmt(x)},{fmt(35.0 - 0.02 * (x + 1.4) ** 2)} L{fmt(x + 0.06 * (x + 1.4))},28"/>'
                       for x in np.arange(-11.6, 9.5, 0.95))
             + "</g>")
    s.append(line([(-7.5, 40.0), (-6.6, 38.3), (-4.6, 37.2), (-1.5, 37.1)], MOUSTACHE_LINE, 0.38))
    s.append(line([(0.3, 36.95), (3.3, 36.7), (5.2, 37.6), (6.0, 39.1)], MOUSTACHE_LINE, 0.38))
    s.append(f'<path d="M-1.45,38.5 Q-0.6,39.0 0.25,38.5 Q0.3,37.2 -0.55,36.6 Q-1.4,37.2 -1.45,38.5 Z" '
             f'fill="{MOUTH}"/>')
    s.append(ellipse(-0.57, 37.15, 0.5, 0.4, TONGUE))

    # -- face
    s.append(path(FACE_HAIR, HAIR))
    s.append(path(FACE_SKIN, SKIN))
    for cx in (-5.3, 3.3):
        s.append(f'<circle cx="{cx}" cy="42.45" r="1.2" fill="{CHEEK}"/>')
        s.append(ellipse(cx - 0.15, 42.95, 0.52, 0.32, "#FDEDE8", turn=10))
    for cx in (-2.5, 0.6):
        s.append(f'<path d="M{fmt(cx - 0.75)},42.95 Q{fmt(cx - 0.7)},44.3 {fmt(cx)},44.3 '
                 f'Q{fmt(cx + 0.7)},44.3 {fmt(cx + 0.75)},42.95" fill="none" stroke="{BROWN}" stroke-width="0.34" '
                 f'stroke-linecap="round"/>')
    s.append(ellipse(-0.9, 41.5, 2.9, 1.8, NOSE_SHADE))
    s.append(ellipse(-0.9, 41.58, 2.72, 1.63, NOSE))
    s.append(ellipse(-0.95, 42.45, 1.3, 0.6, "#FCEAE5"))

    # -- hat brim over the top of the face
    s.append(cloud(BRIM, FUR, FUR_SHADE))

    return f'<g transform="translate(0,{LIFT})">{"".join(s)}</g>', defs


def build_santa():
    canvas = widened_canvas("santa", NEED_S)
    art, defs = santa_art()
    return die_cut(canvas, art, defs, margin_mm=SANTA_MARGIN_MM), canvas


def main() -> None:
    rgba, canvas = build_santa()
    check_and_save("santa", rgba, canvas)
