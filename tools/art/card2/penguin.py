"""The printed penguin for card2 (texture "penguin"), drawn as flat vector art.

The real piece is a die-cut cartoon print that stands just outside the picket
fence: a black-and-white penguin in a pink-and-teal bobble hat with an orange
checked scarf whose tail flies out to one side. It is drawn here as it appears
in the photo taken from the top edge of the open card (the engine mirrors it).

How it was traced: the figure was rectified out of that photo with a local
affine map (scratch only, never stored in the project) at 20 px/mm, and the
outlines below are written in the pixels of that tracing sheet, where they are
easy to compare with the print. TRACE turns sheet pixels into slice
millimetres, so the art scales as a whole from four numbers.

Also home of the helpers shared with gingerbread.py: smooth paths through
points, and die_cut(), which adds the white margin the real pieces have round
the print and guarantees one solid piece of paper with a flat base.

Run with:  python3 tools/build_assets.py --card card2 penguin
"""
import math

import numpy as np
from scipy import ndimage as ndi

from lib.alpha import lint_thin_features, save_slice
from lib.svgraster import SliceCanvas, downsample_rgba, render_svg

# ---- paper ---------------------------------------------------------------------
PAPER_RGB = (250, 247, 240)         # the unprinted card stock of the margin
MARGIN_MM = 0.7                     # white margin round the print (0.6 to 0.9 on the real card)
ROUND_MM = 0.6                      # the die does not follow notches tighter than this radius
OVERSAMPLE = 3                      # the cut line is found on a grid this much finer

# ---- tracing sheet -> slice millimetres -----------------------------------------
SHEET_PX_PER_MM = 20.0
SHEET_ORIGIN = (347.5, 957.0)       # sheet pixel under the middle of the figure, at its lowest ink
SCALE_S = 0.94                      # the sheet is a touch wide: the photo's affine fit is good to ~5 %
SCALE_H = 0.99
LIFT_MM = 0.35                      # lowest ink above the page, so the margin below it is cut off flat

# ---- colours (albedo) ------------------------------------------------------------
BLACK = "#2a2a30"
WHITE = "#ffffff"
CHEEK = "#f5b5be"
BEAK = "#f6ac1c"
BEAK_SHADE = "#e3900f"
FOOT = "#ee8727"
FOOT_SHADE = "#d86f18"
HAT_PINK = "#e78b80"
HAT_RIB = "#d1716a"
HAT_SHINE = "#fbf1ea"
HAT_TEAL = "#4f9b99"
HAT_TEAL_RIB = "#3d8583"
POMPOM = "#ee9a8d"
POMPOM_SHADE = "#dc8077"
SCARF = "#f4a629"
SCARF_SHADE = "#e2881b"
SCARF_LINE = "#fbd680"
FRINGE = "#cf3b30"


# ---- shared helpers ---------------------------------------------------------------
def tracer(origin, scale_s, scale_h, lift_mm=LIFT_MM, px_per_mm=SHEET_PX_PER_MM):
    """Function (u, v) in tracing-sheet pixels -> (s, h) in slice millimetres."""
    def to_mm(u, v):
        return ((u - origin[0]) / px_per_mm * scale_s, (origin[1] - v) / px_per_mm * scale_h + lift_mm)
    return to_mm


def smooth(points, closed=True, tension=1.0) -> str:
    """SVG path data for a Catmull-Rom curve through the points (in millimetres).

    Open curves keep their end points as corners, so a closed outline with one
    sharp corner is an open curve that starts and ends on that corner.
    """
    n = len(points)
    def at(i):
        if closed:
            return points[i % n]
        return points[min(max(i, 0), n - 1)]
    d = [f"M{points[0][0]:.3f},{points[0][1]:.3f}"]
    for i in range(n if closed else n - 1):
        p0, p1, p2, p3 = at(i - 1), at(i), at(i + 1), at(i + 2)
        c1 = (p1[0] + (p2[0] - p0[0]) * tension / 6.0, p1[1] + (p2[1] - p0[1]) * tension / 6.0)
        c2 = (p2[0] - (p3[0] - p1[0]) * tension / 6.0, p2[1] - (p3[1] - p1[1]) * tension / 6.0)
        d.append(f"C{c1[0]:.3f},{c1[1]:.3f} {c2[0]:.3f},{c2[1]:.3f} {p2[0]:.3f},{p2[1]:.3f}")
    if closed:
        d.append("Z")
    return "".join(d)


def polygon(points) -> str:
    return "M" + "L".join(f"{x:.3f},{y:.3f}" for x, y in points) + "Z"


def fill(d: str, colour: str, extra: str = "") -> str:
    return f'<path d="{d}" fill="{colour}" {extra}/>'


def stroke(d: str, colour: str, width_mm: float, extra: str = "") -> str:
    return (f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width_mm:.3f}" '
            f'stroke-linecap="round" stroke-linejoin="round" {extra}/>')


def oval(centre, rx: float, ry: float, colour: str, turn_deg: float = 0.0, extra: str = "") -> str:
    cx, cy = centre
    spin = f'transform="rotate({turn_deg:.2f} {cx:.3f} {cy:.3f})"' if turn_deg else ""
    return f'<ellipse cx="{cx:.3f}" cy="{cy:.3f}" rx="{rx:.3f}" ry="{ry:.3f}" fill="{colour}" {spin} {extra}/>'


def die_cut(canvas: SliceCanvas, body: str, defs: str = "", margin_mm: float = MARGIN_MM,
            round_mm: float = ROUND_MM) -> np.ndarray:
    """Render the print and cut it out with a white margin, as one solid piece of paper.

    The paper is everything within margin_mm of the ink, with notches narrower
    than about 2 * round_mm closed and inner holes filled, cut off flat at the
    page (h = 0). Returns straight-alpha RGBA at the canvas's size.
    """
    ss = OVERSAMPLE
    big = render_svg(canvas.document(body, defs), canvas.width_px * ss, canvas.height_px * ss)
    k = canvas.px_per_mm * ss
    ink = big[..., 3] >= 128
    grown = ndi.distance_transform_edt(~ink) <= (margin_mm + round_mm) * k
    sheet = ndi.distance_transform_edt(grown) > round_mm * k
    sheet = ndi.binary_fill_holes(sheet)
    sheet[int(round(canvas.anchor_px[1] * ss)):] = False
    cover = big[..., 3:4].astype(np.float32) / 255.0
    rgb = big[..., :3].astype(np.float32) * cover + np.array(PAPER_RGB, np.float32) * (1.0 - cover)
    out = np.concatenate([rgb, np.where(sheet, 255.0, 0.0)[..., None]], axis=-1).round().astype(np.uint8)
    return downsample_rgba(out, ss)


def check_piece(name: str, rgba: np.ndarray, px_per_mm: float, anchor_px) -> dict:
    """Refuse art that is not one solid piece standing on the page; return its size and lint."""
    solid = rgba[..., 3] >= 128
    _, pieces = ndi.label(solid)
    if pieces != 1:
        raise RuntimeError(f"{name}: the paper is in {pieces} pieces, it must be one")
    _, holes = ndi.label(~solid)
    if holes != 1:
        raise RuntimeError(f"{name}: the paper has {holes - 1} hole(s)")
    ys, xs = np.nonzero(solid)
    base = xs[ys == ys.max()]
    report = {
        "width_mm": round((xs.max() - xs.min() + 1) / px_per_mm, 2),
        "s_mm": [round((xs.min() - anchor_px[0]) / px_per_mm, 2), round((xs.max() + 1 - anchor_px[0]) / px_per_mm, 2)],
        "height_mm": round((anchor_px[1] - ys.min()) / px_per_mm, 2),
        "lowest_mm": round((anchor_px[1] - ys.max() - 1) / px_per_mm, 2),
        "base_s_mm": [round((base.min() - anchor_px[0]) / px_per_mm, 2),
                      round((base.max() + 1 - anchor_px[0]) / px_per_mm, 2)],
        "base_paper_mm": round(len(base) / px_per_mm, 2),
        **lint_thin_features(rgba, px_per_mm),
    }
    if report["lowest_mm"] > 0.05:
        raise RuntimeError(f"{name}: the figure floats {report['lowest_mm']} mm above the page")
    return report


def lattice(box, angle_deg: float, spacing_mm: float, colour: str, width_mm: float, clip_id: str) -> str:
    """Parallel lines at an angle across a box (s0, h0, s1, h1), clipped to a clip path."""
    s0, h0, s1, h1 = box
    cx, cy = (s0 + s1) / 2.0, (h0 + h1) / 2.0
    reach = math.hypot(s1 - s0, h1 - h0) / 2.0 + spacing_mm
    ca, sa = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    lines = []
    for i in range(-int(reach / spacing_mm) - 1, int(reach / spacing_mm) + 2):
        ox, oy = cx - sa * i * spacing_mm, cy + ca * i * spacing_mm
        lines.append(f"M{ox - ca * reach:.3f},{oy - sa * reach:.3f}L{ox + ca * reach:.3f},{oy + sa * reach:.3f}")
    return stroke("".join(lines), colour, width_mm, f'clip-path="url(#{clip_id})"')


# ---- the penguin --------------------------------------------------------------------
P = tracer(SHEET_ORIGIN, SCALE_S, SCALE_H)


def pts(*uv):
    return [P(u, v) for u, v in uv]


def draw() -> tuple:
    """Return (body, defs) of the penguin in slice millimetres."""
    defs, art = [], []

    # Feet, behind the body.
    left_foot = smooth(pts((166, 921), (146, 938), (139, 951), (150, 957), (176, 956), (200, 946), (210, 930), (190, 918)))
    right_foot = smooth(pts((372, 918), (398, 912), (420, 928), (434, 947), (428, 957), (404, 955), (380, 944), (364, 930)))
    art += [fill(left_foot, FOOT), fill(right_foot, FOOT)]
    art += [stroke(smooth(pts((150, 950), (168, 944), (186, 934)), closed=False), FOOT_SHADE, 0.22),
            stroke(smooth(pts((424, 950), (408, 940), (392, 928)), closed=False), FOOT_SHADE, 0.22)]

    # Scarf tail, flying out behind the body, with its red fringe.
    tail_pts = pts((430, 480), (462, 500), (510, 511), (566, 509), (569, 560), (572, 625), (577, 701),
                   (556, 714), (522, 727), (476, 726), (452, 650), (436, 560))
    tail = polygon(tail_pts)
    defs.append(f'<clipPath id="tail"><path d="{tail}"/></clipPath>')
    fringe = [P(560, 511)]
    teeth = 19
    for i in range(teeth + 1):
        t = i / teeth
        fringe.append(P(584 + 14 * t + (4.5 if i % 2 == 0 else -3.5), 511 + 192 * t))
    fringe.append(P(570, 706))
    art.append(fill(polygon(fringe), FRINGE))
    art.append(fill(tail, SCARF))
    art.append(fill(polygon(pts((436, 560), (500, 600), (560, 600), (590, 660), (594, 700), (556, 714), (522, 727),
                                (476, 726), (452, 650))), SCARF_SHADE, 'clip-path="url(#tail)"'))
    tail_box = (*P(425, 735), *P(600, 475))
    art.append(lattice(tail_box, -24, 2.05, SCARF_LINE, 0.28, "tail"))
    art.append(lattice(tail_box, 60, 2.25, SCARF_LINE, 0.28, "tail"))

    # Body and belly.
    body = smooth(pts((120, 598), (97, 640), (90, 705), (92, 770), (107, 840), (135, 895), (175, 925), (235, 938),
                      (310, 938), (380, 921), (430, 886), (460, 840), (475, 780), (476, 720), (466, 655),
                      (452, 605), (440, 560), (300, 540), (150, 560)))
    belly = smooth(pts((97, 700), (97, 752), (104, 802), (123, 842), (157, 874), (200, 893), (250, 902), (300, 899),
                       (348, 885), (388, 860), (414, 822), (425, 772), (425, 722), (414, 692), (300, 632),
                       (200, 632), (112, 662)))
    art += [fill(body, BLACK), fill(belly, WHITE)]

    # Head: black with a white heart-shaped face set to one side.
    head = smooth(pts((147, 500), (149, 440), (162, 390), (185, 346), (215, 322), (300, 300), (400, 320),
                      (432, 380), (441, 440), (442, 500), (430, 560), (300, 590), (170, 560)))
    face = smooth(pts((275, 367), (262, 351), (243, 342), (217, 341), (192, 353), (171, 386), (158, 430), (153, 470),
                      (152, 505), (165, 545), (290, 566), (392, 545), (394, 500), (392, 450), (387, 402),
                      (373, 362), (350, 341), (322, 335), (298, 343), (284, 356), (275, 367)), closed=False) + "Z"
    art += [fill(head, BLACK), fill(face, WHITE)]

    # Hat: teal crown, pompom, ribbed pink brim with a pale stripe.
    crown = smooth(pts((262, 232), (290, 200), (320, 174), (352, 153), (400, 142), (425, 168), (429, 212),
                       (432, 275), (400, 290), (300, 270), (255, 262)))
    art.append(fill(crown, HAT_TEAL))
    for a, b in (((300, 195), (285, 240)), ((335, 172), (328, 232)), ((372, 165), (372, 238)), ((405, 170), (412, 250))):
        art.append(stroke(polygon(pts(a, b))[:-1], HAT_TEAL_RIB, 0.2))
    pompom = smooth(pts((359, 128), (365, 106), (381, 95), (397, 102), (412, 92), (430, 102), (438, 130),
                        (429, 160), (406, 178), (381, 177), (364, 156)))
    art.append(fill(pompom, POMPOM))
    for a, m, b in (((372, 118), (378, 132), (374, 148)), ((398, 114), (402, 128), (398, 144)),
                    ((420, 118), (424, 134), (416, 152)), ((386, 150), (392, 160), (404, 164))):
        art.append(stroke(smooth(pts(a, m, b), closed=False), POMPOM_SHADE, 0.24))
    brim = smooth(pts((191, 331), (196, 296), (214, 266), (240, 246), (280, 231), (340, 227), (390, 240), (425, 265),
                      (443, 300), (448, 340), (443, 370), (426, 381), (400, 361), (360, 336), (320, 321),
                      (270, 316), (226, 321), (201, 337)))
    defs.append(f'<clipPath id="brim"><path d="{brim}"/></clipPath>')
    art.append(fill(brim, HAT_PINK))
    hub = (318, 760)
    ribs = []
    for i in range(29):
        ang = math.radians(-33 + i * 66 / 28)
        ribs.append(polygon(pts((hub[0] + 360 * math.sin(ang), hub[1] - 360 * math.cos(ang)),
                                (hub[0] + 560 * math.sin(ang), hub[1] - 560 * math.cos(ang))))[:-1])
    art.append(stroke("".join(ribs), HAT_RIB, 0.2, 'clip-path="url(#brim)"'))
    art.append(fill(smooth(pts((224, 262), (238, 251), (285, 245), (330, 243), (348, 250), (341, 262), (290, 268),
                               (240, 271))), HAT_SHINE))

    # Face.
    art += [oval(P(199, 456), 1.02, 1.06, CHEEK), oval(P(331, 463), 1.08, 1.1, CHEEK)]
    for u in (237, 300):
        art.append(oval(P(u, 432), 0.3, 0.6, BLACK))
        art.append(oval(P(u + 1, 424), 0.1, 0.13, WHITE))
    beak = smooth(pts((252, 443), (279, 455), (296, 482), (277, 504), (240, 511), (209, 505), (200, 488), (223, 460)))
    defs.append(f'<clipPath id="beak"><path d="{beak}"/></clipPath>')
    art.append(fill(beak, BEAK))
    art.append(fill(smooth(pts((196, 500), (240, 498), (290, 494), (300, 520), (200, 520))), BEAK_SHADE,
                    'clip-path="url(#beak)"'))

    # Scarf round the neck, over the chin and the top of the body.
    band_pts = pts((121, 500), (150, 496), (186, 512), (222, 531), (265, 541), (310, 543), (355, 537), (395, 522),
                   (424, 500), (438, 479), (456, 520), (458, 606), (380, 640), (300, 650), (230, 646), (150, 612),
                   (116, 585), (115, 540))
    band = smooth(band_pts, tension=0.7)
    defs.append(f'<clipPath id="band"><path d="{band}"/></clipPath>')
    art.append(fill(band, SCARF))
    art.append(fill(smooth(pts((116, 560), (180, 596), (260, 618), (340, 616), (420, 590), (460, 560), (460, 660),
                               (116, 660))), SCARF_SHADE, 'clip-path="url(#band)"'))
    band_box = (*P(110, 655), *P(465, 475))
    art.append(lattice(band_box, -36, 1.95, SCARF_LINE, 0.28, "band"))
    art.append(lattice(band_box, 54, 2.15, SCARF_LINE, 0.28, "band"))
    art.append(fill(smooth(pts((214, 562), (255, 556), (300, 550), (345, 541), (382, 531), (406, 529), (407, 541),
                               (380, 553), (335, 566), (285, 573), (240, 573))), WHITE))

    # Flippers, folded over the scarf.
    left_flipper = smooth(pts((107, 588), (150, 586), (200, 597), (226, 614), (231, 631), (220, 652), (190, 670),
                              (150, 683), (110, 693), (96, 690), (91, 668), (92, 630), (97, 600)))
    right_flipper = smooth(pts((303, 628), (322, 611), (360, 600), (402, 590), (442, 574), (468, 650), (474, 715),
                               (432, 711), (380, 692), (340, 674), (311, 652)))
    art += [fill(left_flipper, BLACK), fill(right_flipper, BLACK)]
    return "".join(art), "".join(defs)


def main() -> None:
    canvas = SliceCanvas.for_texture("penguin")
    body, defs = draw()
    rgba = die_cut(canvas, body, defs)
    print("penguin:", check_piece("penguin", rgba, canvas.px_per_mm, canvas.anchor_px))
    save_slice("penguin", rgba, canvas.px_per_mm, canvas.anchor_px)


if __name__ == "__main__":
    main()
