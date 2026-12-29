"""The snowy Christmas tree for card2: textures tree_0, tree_1 and tree_2.

The real tree is a sliceform: printed fir slices slotted together in two
directions. The two middle slices (tree_0) are the full tree with the star;
the slices one and two steps out from the middle (tree_1, tree_2) are
smaller firs, so together they fill out a cone. Each slice is a stack of
drooping bough tiers in dark green with snow lying on the upper edges,
yellow and red baubles, strings of pale beads, and the thin cream margin the
die-cut leaves round the print.

Everything is drawn procedurally (seeded, so builds are repeatable).

Run with:  python3 tools/build_assets.py --card card2 tree
"""
import math
import random

import numpy as np
from scipy import ndimage as ndi

from lib.alpha import lint_thin_features, save_slice
from lib.svgraster import SliceCanvas

GREEN_DARK = "#103D30"
GREEN = "#1A5A47"
GREEN_LIGHT = "#2E8C74"
SNOW = "#FCFCF8"
SNOW_SHADE = "#D5E3E6"
YELLOW = "#F5C727"
YELLOW_LIGHT = "#FBE58A"
RED = "#B8432B"
RED_LIGHT = "#D9735A"
BEAD = "#F4E9A6"
MARGIN = "#F1E9CF"          # die-cut margin
STAR = "#F8C81C"
STAR_LIGHT = "#FCE270"
STAR_DARK = "#E0A410"

MARGIN_W = 0.42             # mm of cream showing round the print

# name -> (height of the green, half-width at the foot, number of tiers, star?, seed)
SLICES = {
    "tree_0": (71.5, 25.0, 8, True, 3),
    "tree_1": (55.0, 23.0, 6, False, 11),
    "tree_2": (37.0, 19.0, 4, False, 23),
}


def fmt(points) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def tier_outline(rng, y_top, y_bot, w_top, w_bot):
    """One tier of boughs as a closed path (y up), and its two upper edges.

    The tier is a skirt: narrow where it comes out from under the tier above,
    spreading to drooping tips, with a ragged hem of needle fingers.
    """
    fingers = max(5, int(round(2 * w_bot / 3.1)))
    hem = []
    for i in range(fingers + 1):
        t = i / fingers
        x = -w_bot + 2 * w_bot * t
        # Tips hang lowest about two thirds of the way out.
        sag = 1.6 * math.sin(math.pi * min(1.0, abs(x) / w_bot) ** 1.3)
        hem.append((x + rng.uniform(-0.35, 0.35), y_bot - sag + rng.uniform(-0.5, 0.5)))
    left_tip, right_tip = (-w_bot, y_bot + 1.2), (w_bot, y_bot + 1.2)

    def side(top, tip, sign):
        """Upper edge from the top of the tier out to its tip, with two needle bumps."""
        (x0, y0), (x1, y1) = top, tip
        pts = [top]
        for t in (0.3, 0.55, 0.78):
            bx, by = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            out = rng.uniform(1.6, 2.6)
            pts += [(bx - sign * 0.5, by - rng.uniform(1.4, 2.0)), (bx + sign * out, by - 0.4)]
        pts.append(tip)
        return pts

    left = side((-w_top, y_top), left_tip, -1)
    right = side((w_top, y_top), right_tip, 1)
    d = [f"M{-w_top:.2f},{y_top:.2f}"]
    d.append("L" + fmt(left[1:]))
    # Hem: from the left tip in to the first valley, then finger by finger.
    valley = lambda a, b: ((a[0] + b[0]) / 2, max(a[1], b[1]) + rng.uniform(2.0, 3.0))  # noqa: E731
    d.append(f"L{hem[0][0]:.2f},{hem[0][1]:.2f}")
    for a, b in zip(hem, hem[1:]):
        vx, vy = valley(a, b)
        d.append(f"Q{a[0] + 0.5:.2f},{vy - 0.6:.2f} {vx:.2f},{vy:.2f} Q{b[0] - 0.5:.2f},{vy - 0.6:.2f} {b[0]:.2f},{b[1]:.2f}")
    d.append("L" + fmt(reversed(right[1:])))
    d.append(f"L{w_top:.2f},{y_top:.2f} Z")
    return " ".join(d), left, right


def snow_patch(rng, cx, cy, width, depth, lean=0.0):
    """A dollop of snow: rounded on top, scalloped underneath, with a cool
    shade along its lower side. (cx, cy) is the middle of its top; `lean`
    tilts it down toward one side, as snow lies on a drooping bough."""
    half = width / 2
    lobes = max(2, int(round(width / 2.4)))
    top = [(cx - half, cy - lean * -half * 0 - abs(lean) * 0), ]
    y_at = lambda x: cy - lean * (x - cx)   # noqa: E731
    d = [f"M{cx - half:.2f},{y_at(cx - half) - depth * 0.35:.2f}",
         f"Q{cx - half:.2f},{y_at(cx - half) + 0.9:.2f} {cx - half * 0.55:.2f},{y_at(cx - half * 0.55) + 0.8:.2f}",
         f"Q{cx:.2f},{y_at(cx) + 1.5:.2f} {cx + half * 0.55:.2f},{y_at(cx + half * 0.55) + 0.8:.2f}",
         f"Q{cx + half:.2f},{y_at(cx + half) + 0.9:.2f} {cx + half:.2f},{y_at(cx + half) - depth * 0.35:.2f}"]
    step = width / lobes
    for i in range(lobes):
        x1 = cx + half - (i + 1) * step
        xm = x1 + step / 2
        drop = depth * rng.uniform(0.75, 1.25)
        d.append(f"Q{xm:.2f},{y_at(xm) - drop - 0.9:.2f} {x1:.2f},{y_at(x1) - depth * 0.35:.2f}")
    path = " ".join(d) + " Z"
    return (f'<path d="{path}" transform="translate(0,-0.55)" fill="{SNOW_SHADE}"/>'
            f'<path d="{path}" fill="{SNOW}"/>')


def build_tree(name: str):
    """Returns (rgba, canvas) for one tree slice."""
    height, foot, tiers, star, seed = SLICES[name]
    rng = random.Random(seed)
    canvas = SliceCanvas.for_texture(name)

    # Tier bottoms from the foot up; each tier overlaps the one below.
    step = height / (tiers + 0.35)
    shapes = []
    for i in range(tiers):
        y_bot = 2.6 + i * step
        y_top = min(height, y_bot + step * 1.75)
        frac = 1 - i / tiers
        w_bot = foot * (0.16 + 0.84 * frac ** 1.08) * rng.uniform(0.96, 1.04)
        w_top = max(0.9, w_bot * 0.34) if i < tiers - 1 else 0.5
        shapes.append((tier_outline(rng, y_top, y_bot, w_top, w_bot), y_top, y_bot, w_bot))

    defs, margin, body = [], [], []
    for i, ((d, left, right), y_top, y_bot, w_bot) in enumerate(shapes):
        defs.append(f'<clipPath id="t{i}"><path d="{d}"/></clipPath>')
        margin.append(f'<path d="{d}" fill="{MARGIN}" stroke="{MARGIN}" stroke-width="{2 * MARGIN_W}" '
                      f'stroke-linejoin="round"/>')
    # A solid core so the slice is one piece of paper whatever the hems do.
    margin.append(f'<path d="M{-foot * 0.16:.2f},3.5 L{foot * 0.16:.2f},3.5 L0.4,{height - 3:.2f} L-0.4,{height - 3:.2f} Z" '
                  f'fill="{GREEN_DARK}"/>')

    for i, ((d, left, right), y_top, y_bot, w_bot) in enumerate(shapes):
        g = [f'<path d="{d}" fill="{GREEN}"/>']
        # The tier above shades the top of this one.
        g.append(f'<ellipse cx="0" cy="{y_top - 1:.2f}" rx="{w_bot * 0.5:.2f}" ry="{(y_top - y_bot) * 0.42:.2f}" '
                 f'fill="{GREEN_DARK}" opacity="0.75"/>')
        # Brushed needles: lighter strokes fanning down and out.
        for _ in range(int(w_bot * 1.3) + 3):
            x = rng.uniform(-w_bot * 0.9, w_bot * 0.9)
            y = rng.uniform(y_bot + 0.5, y_bot + (y_top - y_bot) * 0.55)
            lean = 0.9 * x / max(w_bot, 1)
            length = rng.uniform(2.0, 3.6)
            g.append(f'<path d="M{x:.2f},{y + length:.2f} q{lean * 0.4:.2f},{-length * 0.6:.2f} {lean * length * 0.7:.2f},{-length:.2f}" '
                     f'fill="none" stroke="{GREEN_LIGHT}" stroke-width="{rng.uniform(0.45, 0.8):.2f}" stroke-linecap="round" '
                     f'opacity="{rng.uniform(0.55, 0.95):.2f}"/>')
        # Snow lying on the boughs: dollops on the shoulders that stick out
        # past the tier above, and smaller ones peeping from under its hem.
        (lx0, ly0), (lx1, ly1) = left[0], left[-1]
        for sign in (-1, 1):
            for t in ((0.24, 0.5, 0.76) if w_bot > 9 else (0.36, 0.66)):
                if w_bot < 4 and t > 0.5:
                    continue
                x = sign * abs(lx0 + (lx1 - lx0) * t) * rng.uniform(0.86, 0.96)
                y = ly0 + (ly1 - ly0) * t - rng.uniform(0.9, 1.5)
                slope = (ly1 - ly0) / (lx1 - lx0)          # of the left edge: positive
                g.append(snow_patch(rng, x, y, min(10.5, 3.0 + w_bot * 0.3) * rng.uniform(0.85, 1.15),
                                    rng.uniform(1.7, 2.5), lean=sign * slope * 0.75))
        if i + 1 < len(shapes):
            hem_above = shapes[i + 1][2]
            inner = shapes[i + 1][3] * 0.7
            for k in range(max(0, int(inner / 3.6))):
                x = rng.uniform(-inner, inner)
                g.append(snow_patch(rng, x, hem_above - rng.uniform(0.6, 1.6), rng.uniform(4.0, 7.0),
                                    rng.uniform(1.3, 2.0), lean=0.25 * x / max(inner, 1)))
        # A string of beads swagged across the tier.
        if w_bot > 5:
            y_bead = y_bot + (y_top - y_bot) * rng.uniform(0.2, 0.3)
            x_bead = w_bot * 0.82
            g.append(f'<path d="M{-x_bead:.2f},{y_bead + 1.5:.2f} Q0,{y_bead - 2.6:.2f} {x_bead:.2f},{y_bead + 1.5:.2f}" '
                     f'fill="none" stroke="{BEAD}" stroke-width="0.85" stroke-linecap="round" stroke-dasharray="0 1.7"/>')
        # Baubles hanging near the hem.
        for k in range(max(1, int(w_bot / 6.5))):
            x = rng.uniform(-w_bot * 0.8, w_bot * 0.8)
            y = rng.uniform(y_bot + 1.0, y_bot + 3.4)
            colour, light = ((YELLOW, YELLOW_LIGHT) if rng.random() < 0.58 else (RED, RED_LIGHT))
            rx, ry = rng.uniform(1.35, 1.75), rng.uniform(1.6, 2.0)
            g.append(f'<ellipse cx="{x:.2f}" cy="{y:.2f}" rx="{rx:.2f}" ry="{ry:.2f}" fill="{colour}"/>')
            g.append(f'<ellipse cx="{x - rx * 0.3:.2f}" cy="{y + ry * 0.3:.2f}" rx="{rx * 0.3:.2f}" ry="{ry * 0.3:.2f}" '
                     f'fill="{light}"/>')
        # A dark line under the hem of the tier above keeps the tiers apart.
        body.append(f'<path d="{d}" transform="translate(0,-0.7)" fill="{GREEN_DARK}" clip-path="none"/>' if i else "")
        body.append(f'<g clip-path="url(#t{i})">{"".join(g)}</g>')

    if star:
        cy, r_out, r_in = height + 4.2, 5.2, 2.25
        pts = []
        for k in range(10):
            a = math.pi / 2 + k * math.pi / 5
            r = r_out if k % 2 == 0 else r_in
            pts.append((r * math.cos(a), cy + r * math.sin(a)))
        margin.append(f'<polygon points="{fmt(pts)}" fill="{MARGIN}" stroke="{MARGIN}" stroke-width="{2 * MARGIN_W}" '
                      f'stroke-linejoin="round"/>')
        margin.append(f'<rect x="-1.1" y="{height - 4:.2f}" width="2.2" height="5" fill="{MARGIN}"/>')
        body.append(f'<polygon points="{fmt(pts)}" fill="{STAR}"/>')
        for k in range(0, 10, 2):       # one facet of each point lighter, one darker
            tip, nxt, prv = pts[k], pts[(k + 1) % 10], pts[(k - 1) % 10]
            body.append(f'<polygon points="{fmt([(0, cy), tip, nxt])}" fill="{STAR_LIGHT}"/>')
            body.append(f'<polygon points="{fmt([(0, cy), tip, prv])}" fill="{STAR}"/>')
        body.append(f'<polygon points="{fmt(pts)}" fill="none" stroke="{STAR_DARK}" stroke-width="0.25" stroke-linejoin="round"/>')

    rgba = canvas.render("".join(margin) + "".join(body), "".join(defs))
    return rgba, canvas


def largest_piece(rgba: np.ndarray) -> np.ndarray:
    """Drop any crumbs of paper not joined to the main piece."""
    labels, count = ndi.label(rgba[..., 3] >= 128)
    if count <= 1:
        return rgba
    sizes = ndi.sum(np.ones_like(labels), labels, range(1, count + 1))
    keep = labels == (1 + int(np.argmax(sizes)))
    out = rgba.copy()
    out[~keep & (rgba[..., 3] >= 128)] = 0
    return out


def main() -> None:
    for name in SLICES:
        rgba, canvas = build_tree(name)
        rgba = largest_piece(rgba)
        save_slice(name, rgba, canvas.px_per_mm, canvas.anchor_px)
        print(f"  {name}: {rgba.shape[1]}x{rgba.shape[0]} px, lint {lint_thin_features(rgba, canvas.px_per_mm)}")
