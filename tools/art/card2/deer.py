"""The reindeer for card2 (texture "deer"): a flat printed cartoon, die-cut with a cream margin.

Drawn as vector art in slice millimetres (s to the right, h up from the page)
and traced from the open-card photo after rectifying the plane it stands in:
a slim fawn seen from its left side, rump and upturned tail on the left, four
long legs, a level back with pale spots, the head raised on a slender neck
with the smiling snout to the right, ear laid back, red collar with gold dots
and a bell, and pale antlers sweeping back over the body.

The antlers are much finer than the rest, so they are drawn as bare paper
strips with a narrow printed core instead of carrying the full margin. In the
front photo the real antlers are bent back out of the plane and in shadow;
their length and branching follow the two photos taken from behind.

Run with:  python3 tools/build_assets.py --card card2 deer
"""
import math

from .santa import (PAPER, check_and_save, clip, die_cut, ellipse, fmt, line, path, poly, smooth,
                    widened_canvas)

LIFT = 0.45                # the print stops this far above the page; paper margin fills the rest
MARGIN_MM = 0.5            # the real deer has a finer margin than Santa, and slender legs

COAT = "#DA632E"
COAT_DARK = "#BD4E27"      # the two far legs
COAT_LIGHT = "#E47A41"     # the sheen on the haunch
EAR_INNER = "#B9452B"
CREAM = "#F8E6C2"
CREAM_SHADE = "#E7C994"
BLUSH = "#F3B5AC"
HOOF = "#4A3B36"
HOOF_BAND = "#8A7A72"
NOSE = "#2E2422"
BROWN = "#5A2E1F"
COLLAR = "#B3262D"
DOT = "#F6BD55"
BELL = "#F1A52C"
BELL_DARK = "#C77F1A"
ANTLER = "#E6D7AE"
ANTLER_PAPER_MM = 1.25      # width of the paper strip
ANTLER_PRINT_MM = 0.65      # width of the printed core

BODY = [(-16.3, 33.2, "c"), (-14.9, 32.2), (-13.3, 31.0), (-11.7, 30.0), (-8.5, 29.9), (-5.0, 29.8), (-2.0, 29.4),
        (0.5, 28.8), (3.0, 28.3), (4.8, 28.4), (5.8, 29.1), (6.0, 30.7), (5.6, 32.7), (5.2, 34.5), (5.0, 35.7),
        (5.6, 37.0), (6.6, 37.9), (7.8, 38.2), (9.0, 37.9), (11.5, 36.5), (14.0, 35.1), (15.8, 34.2), (17.2, 34.0),
        (17.9, 33.3), (17.6, 32.3), (16.4, 31.6), (13.9, 31.1), (11.8, 30.7), (10.8, 30.4), (10.2, 29.8),
        (9.9, 28.2), (9.3, 26.4), (9.0, 24.8), (9.0, 23.6), (7.9, 21.6), (6.6, 19.4), (5.0, 18.9), (4.3, 18.2),
        (3.1, 15.8), (1.0, 13.9), (-0.5, 12.2), (-1.3, 9.3), (-1.65, 5.5), (-1.75, 1.9, "c"), (-3.45, 1.9, "c"),
        (-3.3, 5.5), (-3.0, 9.3), (-2.2, 12.6), (-0.6, 14.9), (0.2, 16.4), (0.2, 17.3, "c"), (-3.5, 17.5),
        (-7.2, 17.7), (-10.0, 16.3), (-12.2, 15.2), (-13.9, 14.2), (-15.2, 12.2), (-15.9, 9.3), (-16.0, 5.5),
        (-16.0, 1.9, "c"), (-17.7, 1.9, "c"), (-17.6, 5.5), (-17.4, 9.3), (-16.9, 12.5), (-16.0, 14.8),
        (-14.6, 16.6), (-13.8, 19.0), (-13.5, 22.0), (-13.2, 25.0), (-12.9, 27.2), (-13.2, 28.7, "c"),
        (-13.7, 28.6, "c"), (-13.9, 29.5, "c"), (-14.5, 29.5, "c"), (-14.8, 30.4, "c"), (-15.6, 31.3)]
FAR_HIND = [(-7.6, 18.2), (-4.2, 18.2), (-4.6, 16.2), (-6.4, 14.6), (-7.5, 12.2), (-7.9, 9.3), (-7.6, 5.5),
            (-7.2, 1.9, "c"), (-8.8, 1.9, "c"), (-9.2, 5.5), (-9.5, 9.3), (-9.4, 12.2), (-9.0, 14.6), (-8.0, 16.6)]
FAR_FORE = [(4.2, 20.0), (7.9, 21.8), (7.0, 19.0), (6.3, 17.3), (5.3, 14.6), (5.0, 12.0), (4.9, 9.3), (5.4, 5.5),
            (6.0, 1.9, "c"), (4.4, 1.9, "c"), (3.8, 5.5), (3.3, 9.3), (3.2, 12.0), (3.4, 14.7), (3.8, 17.5)]
# (top-left, top-right, toe, heel) of each hoof; the toes point forward.
HOOVES = [[(-17.8, 2.0), (-15.9, 2.0), (-15.1, 0.0), (-18.1, 0.0)],
          [(-8.9, 2.0), (-7.1, 2.0), (-6.2, 0.0), (-9.2, 0.0)],
          [(-3.55, 2.0), (-1.65, 2.0), (-0.7, 0.0), (-3.8, 0.0)],
          [(4.3, 2.0), (6.1, 2.0), (7.1, 0.0), (4.1, 0.0)]]
BELLY = [(-5.7, 21.4, "c"), (-5.0, 20.6, "c"), (-4.4, 21.3, "c"), (-3.7, 20.5, "c"), (-2.9, 21.2, "c"),
         (-2.0, 20.6, "c"), (0.2, 20.7, "c"), (0.2, 17.3, "c"), (-3.5, 17.5), (-7.3, 17.7, "c")]
BELLY_SHADE = [(-7.3, 17.7), (-3.5, 17.5), (0.2, 17.3), (0.2, 18.6), (-3.5, 18.8), (-6.9, 19.0)]
CHEST = [(5.2, 24.0, "c"), (8.95, 23.5, "c"), (7.9, 21.6), (6.6, 19.6), (4.4, 19.0, "c"), (4.5, 21.5)]
NECK_STRIPE = [(10.2, 29.8), (9.9, 28.2), (9.3, 26.4), (9.0, 24.8, "c"), (7.8, 25.3, "c"), (8.2, 27.2), (8.6, 29.0),
               (8.7, 30.5)]
FACE = [(8.1, 33.8, "c"), (8.9, 34.6), (10.3, 34.75), (13.0, 33.85), (15.7, 32.9), (16.4, 31.6), (13.9, 31.1),
        (11.8, 30.7), (10.8, 30.4), (10.2, 29.8, "c"), (8.6, 30.0, "c"), (9.1, 30.9, "c"), (8.2, 31.3, "c"),
        (8.8, 31.9, "c"), (7.9, 32.4, "c"), (8.6, 32.9, "c")]
EAR = [(1.9, 38.5, "c"), (3.5, 38.4), (5.2, 37.8), (6.1, 36.8), (5.3, 35.0), (3.9, 36.0), (2.7, 37.3)]
EAR_IN = [(2.5, 38.15, "c"), (4.5, 37.6), (5.2, 36.5), (4.2, 36.6), (3.1, 37.4)]
SPOTS = [(-10.0, 28.8, 0.42, 0.30), (-8.8, 28.5, 0.55, 0.38), (-7.4, 29.2, 0.80, 0.50), (-6.1, 28.2, 0.58, 0.40),
         (-4.8, 28.9, 0.40, 0.28)]
COLLAR_BACK, COLLAR_FRONT = (5.9, 29.3), (9.3, 24.4)
# Each antler strand: points from the head upward.
ANTLERS = [
    [(7.6, 37.6), (6.9, 41.0), (5.7, 45.0), (4.2, 50.5), (2.5, 56.2)],      # near beam
    [(7.3, 39.2), (7.5, 41.8), (8.0, 44.4)],                                # its brow tine
    [(5.0, 47.6), (3.0, 50.0), (0.3, 52.4)],                                # its back branch
    [(6.7, 37.5), (5.0, 40.6), (2.6, 44.4), (0.2, 48.2), (-2.7, 52.8)],     # far beam
    [(4.5, 41.4), (2.6, 42.1), (0.5, 42.5)],                                # its low back tine
    [(0.7, 47.4), (-1.8, 48.8), (-4.5, 49.6)],                              # its back branch
]


def deer_art():
    """Returns (svg, defs) for the printed deer, in slice millimetres."""
    body_d = smooth(BODY)
    defs = clip("body", body_d)
    s = []

    # -- the two far legs, a shade darker
    s.append(path(FAR_HIND, COAT_DARK))
    s.append(path(FAR_FORE, COAT_DARK))

    # -- ear (behind the head), then the body in one piece
    s.append(path(EAR, COAT))
    s.append(path(EAR_IN, EAR_INNER))
    s.append(f'<path d="{body_d}" fill="{COAT}"/>')

    # -- flat shading and markings on the coat
    s.append(f'<g clip-path="url(#body)">'
             + ellipse(-11.2, 23.6, 1.9, 4.2, COAT_LIGHT, turn=-6)
             + path(BELLY, CREAM) + poly(BELLY_SHADE, CREAM_SHADE)
             + path(CHEST, CREAM) + path(NECK_STRIPE, CREAM) + path(FACE, CREAM)
             + ellipse(10.0, 32.6, 1.0, 0.8, BLUSH)
             + "</g>")
    for cx, cy, rx, ry in SPOTS:
        s.append(ellipse(cx, cy, rx, ry, CREAM, turn=-4))

    # -- hooves
    for hoof in HOOVES:
        s.append(poly(hoof, HOOF))
        (x0, y0), (x1, y1) = hoof[0], hoof[1]
        s.append(poly([(x0, y0), (x1, y1), (x1 + 0.1, y1 - 0.35), (x0 - 0.05, y0 - 0.35)], HOOF_BAND))

    # -- face: nose, smile, eye
    s.append(ellipse(16.85, 33.05, 1.25, 1.0, NOSE, turn=-28))
    s.append(line([(10.75, 32.75), (10.85, 32.25), (11.9, 31.6), (13.6, 31.25), (15.6, 31.2)], BROWN, 0.36))
    s.append(ellipse(10.3, 35.15, 0.46, 0.62, CREAM, turn=-20))
    s.append(f'<circle cx="10.38" cy="35.36" r="0.33" fill="{BROWN}"/>')

    # -- collar with dots and a bell
    (bx, by), (fx, fy) = COLLAR_BACK, COLLAR_FRONT
    length = ((fx - bx) ** 2 + (fy - by) ** 2) ** 0.5
    ux, uy = (fx - bx) / length, (fy - by) / length
    half = 0.82
    s.append(poly([(bx - uy * half - ux * 0.3, by + ux * half - uy * 0.3),
                   (bx + uy * half - ux * 0.3, by - ux * half - uy * 0.3),
                   (fx + uy * half, fy - ux * half), (fx - uy * half, fy + ux * half)], COLLAR))
    turn = math.degrees(math.atan2(uy, ux))
    for t in (0.1, 0.31, 0.52, 0.72):
        s.append(ellipse(bx + ux * length * t, by + uy * length * t, 0.47, 0.37, DOT, turn=turn))
    s.append(f'<circle cx="{fmt(fx + 0.1)}" cy="{fmt(fy - 0.25)}" r="0.78" fill="{BELL}"/>')
    s.append(line([(fx - 0.25, fy - 0.55), (fx + 0.45, fy - 0.45)], BELL_DARK, 0.2))

    return f'<g transform="translate(0,{LIFT})">{"".join(s)}</g>', defs


def antler_svg() -> str:
    """Bare paper strips with a printed core; they pass under the head."""
    strips = "".join(line(strand, PAPER, ANTLER_PAPER_MM) for strand in ANTLERS)
    cores = "".join(line(strand, ANTLER, ANTLER_PRINT_MM) for strand in ANTLERS)
    return f'<g transform="translate(0,{LIFT})">{strips}{cores}</g>'


def build_deer():
    canvas = widened_canvas("deer")
    art, defs = deer_art()
    return die_cut(canvas, art, defs, bare=antler_svg(), margin_mm=MARGIN_MM), canvas


def main() -> None:
    rgba, canvas = build_deer()
    check_and_save("deer", rgba, canvas)
