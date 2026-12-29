"""The printed gingerbread man for card2 (texture "gingerbread"), drawn as flat vector art.

The real piece is a die-cut cartoon print that stands just outside the picket
fence: a golden biscuit with both arms out, white icing hair, cuffs and
buttons, pink cheeks and a red bow. It is drawn here as it appears in the
photo taken from the top edge of the open card (the engine mirrors it).

Traced the same way as the penguin (see penguin.py, which also holds the
shared helpers): outlines are written in the pixels of a 20 px/mm rectified
tracing sheet and P turns them into slice millimetres.

Run with:  python3 tools/build_assets.py --card card2 gingerbread
"""
import math

from lib.alpha import save_slice
from lib.svgraster import SliceCanvas

from .penguin import check_piece, die_cut, fill, oval, polygon, smooth, stroke, tracer

# ---- tracing sheet -> slice millimetres -----------------------------------------
SHEET_ORIGIN = (277.5, 888.0)       # sheet pixel under the middle of the figure, at its lowest ink
SCALE_S = 0.92                      # the sheet is a touch wide: the photo's affine fit is good to ~5 %
SCALE_H = 0.955

# ---- colours (albedo) ------------------------------------------------------------
BISCUIT = "#dd9238"
BISCUIT_EDGE = "#b46a20"            # the darker shade round every part of the biscuit
EDGE_MM = 0.24                      # how far that shade shows outside the traced outline
ICING = "#ffffff"
ICING_EDGE = "#fbe3b4"              # the cream line the print has round its white icing
ICING_LINE = "#fce9c2"              # piped lines
CAP_LINE = "#d8c7a6"
BROWN = "#5a2a1b"
CHEEK = "#ea529d"
BOW = "#d8363a"
BOW_SHADE = "#b3262d"
BOW_SHINE = "#fde4e0"
KNOT = "#ef8b8c"
BUTTON_DOT = "#d9a465"

P = tracer(SHEET_ORIGIN, SCALE_S, SCALE_H)


def pts(*uv):
    return [P(u, v) for u, v in uv]


def piped(points, width_mm: float, extra: str = "") -> str:
    """A line of white icing with its cream edge."""
    d = smooth(pts(*points), closed=False)
    return stroke(d, ICING_EDGE, width_mm + 0.3, extra) + stroke(d, ICING, width_mm, extra)


def long_oval(top_uv, end_uv, half_width_px: float, extra_px: float = 0.0) -> list:
    """Sheet points round an ellipse whose long axis runs from top_uv to end_uv."""
    cu, cv = (top_uv[0] + end_uv[0]) / 2.0, (top_uv[1] + end_uv[1]) / 2.0
    au, av = (end_uv[0] - top_uv[0]) / 2.0, (end_uv[1] - top_uv[1]) / 2.0
    length = math.hypot(au, av)
    au, av = au * (length + extra_px) / length, av * (length + extra_px) / length
    bu, bv = -av / math.hypot(au, av) * half_width_px, au / math.hypot(au, av) * half_width_px
    return [(cu + au * math.cos(t) + bu * math.sin(t), cv + av * math.cos(t) + bv * math.sin(t))
            for t in (i * math.pi / 8.0 for i in range(16))]


def draw() -> tuple:
    """Return (body, defs) of the gingerbread man in slice millimetres."""
    defs, art = [], []

    # ---- biscuit ----
    legs = smooth(pts((302, 747), (297, 790), (281, 836), (253, 876), (220, 888), (190, 876), (172, 836), (165, 780),
                      (166, 720), (172, 640), (180, 560), (192, 480), (215, 392), (290, 352), (370, 392), (396, 480),
                      (412, 540), (428, 620), (440, 700), (443, 770), (440, 832), (425, 872), (395, 888),
                      (361, 876), (333, 836), (314, 790), (302, 747)), closed=False) + "Z"
    left_arm = smooth(pts((215, 338), (165, 343), (125, 318), (85, 300), (55, 310), (42, 338), (48, 372), (75, 407),
                          (125, 428), (172, 455), (200, 475), (230, 420)))
    right_arm = smooth(pts((350, 345), (400, 358), (440, 336), (472, 318), (498, 322), (513, 352), (508, 390),
                           (482, 424), (440, 450), (400, 472), (370, 480), (340, 420)))
    head = smooth(pts((270, 77), (330, 88), (378, 125), (402, 180), (407, 245), (392, 305), (360, 350), (310, 372),
                      (240, 372), (190, 345), (152, 300), (137, 240), (142, 180), (165, 125), (212, 88)))
    defs.append(f'<clipPath id="legs"><path d="{legs}"/></clipPath>')
    defs.append(f'<clipPath id="head"><path d="{head}"/></clipPath>')
    parts = (legs, left_arm, right_arm, head)
    art += [stroke(d, BISCUIT_EDGE, 2 * EDGE_MM) for d in parts]
    art += [fill(d, BISCUIT) for d in parts[:3]]

    # ---- icing on the body ----
    art.append(piped([(116, 316), (89, 335), (112, 360), (82, 387), (104, 410)], 0.85))
    art.append(stroke(smooth(pts((130, 326), (121, 365), (132, 412)), closed=False), ICING_LINE, 0.26))
    art.append(piped([(452, 331), (479, 346), (455, 368), (486, 390), (468, 413)], 0.85))
    art.append(stroke(smooth(pts((436, 340), (440, 380), (460, 422)), closed=False), ICING_LINE, 0.26))
    for (top_uv, end_uv) in (((214, 558), (201, 682)), ((389, 600), (409, 754))):
        for grow, colour in ((3.0, ICING_EDGE), (0.0, ICING)):
            art.append(fill(smooth(pts(*long_oval(top_uv, end_uv, 20.0 + grow, grow))), colour))
    for u, v in ((301, 495), (305, 561), (307, 626), (310, 688)):
        art += [oval(P(u, v), 0.84, 0.84, ICING_EDGE), oval(P(u, v), 0.68, 0.68, ICING),
                oval(P(u, v), 0.22, 0.22, BUTTON_DOT)]
    clip_legs = 'clip-path="url(#legs)"'
    art.append(stroke(smooth(pts((160, 766), (190, 781), (210, 796), (228, 784), (245, 790), (262, 807), (280, 792),
                                 (300, 782)), closed=False), ICING_LINE, 0.26, clip_legs))
    art.append(piped([(160, 788), (190, 804), (209, 824), (227, 806), (242, 812), (259, 836), (276, 816), (298, 804)],
                     0.85, clip_legs))
    art.append(stroke(smooth(pts((316, 770), (345, 785), (365, 797), (385, 780), (400, 768), (425, 777), (448, 792)),
                             closed=False), ICING_LINE, 0.26, clip_legs))
    art.append(piped([(318, 800), (350, 813), (368, 831), (386, 806), (401, 796), (421, 806), (448, 828)],
                     0.85, clip_legs))

    # ---- head ----
    art.append(fill(head, BISCUIT))
    for bean in (((156, 347), 0.86, 0.72), ((412, 357), 0.84, 0.72)):
        (u, v), rx, ry = bean
        art += [oval(P(u, v), rx + 0.15, ry + 0.15, ICING_EDGE), oval(P(u, v), rx, ry, ICING)]
    art.append(stroke(smooth(pts((151, 196), (146, 242), (163, 298), (203, 346)), closed=False), ICING_LINE, 0.3))
    art.append(stroke(smooth(pts((399, 200), (401, 250), (389, 304), (360, 350)), closed=False), ICING_LINE, 0.3))

    # Icing hair: the top of the head, ending in a row of round drips.
    drips = [((160, 160), 38), ((222, 164), 27), ((277, 168), 30), ((334, 172), 28), ((390, 166), 32)]
    clip_head = 'clip-path="url(#head)"'
    top = polygon(pts((100, 40), (100, 160), *[c for c, _ in drips], (440, 166), (440, 40)))
    drop = 25 / 20.0 * SCALE_H
    art += [oval(P(*c), r / 20.0 * SCALE_S + 0.16, drop + 0.16, ICING_EDGE, extra=clip_head) for c, r in drips]
    art.append(fill(top, ICING, clip_head))
    art += [oval(P(*c), r / 20.0 * SCALE_S, drop, ICING, extra=clip_head) for c, r in drips]
    for arc in (((208, 108), (270, 94), (338, 108)), ((192, 127), (270, 112), (354, 128)),
                ((212, 143), (270, 131), (334, 145))):
        art.append(stroke(smooth(pts(*arc), closed=False), CAP_LINE, 0.16))

    # Face.
    for a, b in (((216, 209), (241, 210)), ((301, 212), (327, 215))):
        d = polygon(pts(a, b))[:-1]
        art += [stroke(d, ICING_EDGE, 1.1), stroke(d, ICING, 0.82)]
    art += [oval(P(231, 241), 0.31, 0.8, BROWN), oval(P(316, 244), 0.31, 0.8, BROWN)]
    art.append(stroke(smooth(pts((242, 270), (257, 286), (277, 293), (298, 288), (313, 273)), closed=False),
                      BROWN, 0.42))
    art += [oval(P(200, 271), 1.1, 1.15, CHEEK), oval(P(345, 279), 1.13, 1.17, CHEEK)]

    # ---- bow ----
    art.append(fill(polygon(pts((283, 381), (298, 392), (276, 478), (257, 456), (231, 466))), BOW))
    art.append(fill(polygon(pts((289, 392), (305, 380), (373, 470), (345, 457), (322, 474))), BOW))
    art.append(stroke(polygon(pts((288, 392), (262, 452)))[:-1], BOW_SHADE, 0.3))
    art.append(stroke(polygon(pts((300, 392), (338, 452)))[:-1], BOW_SHADE, 0.3))
    left_loop = smooth(pts((289, 375), (264, 346), (241, 330), (225, 332), (218, 355), (221, 382), (240, 393),
                           (264, 389)))
    right_loop = smooth(pts((296, 375), (318, 348), (336, 332), (352, 336), (362, 360), (361, 383), (341, 393),
                            (315, 389)))
    art += [fill(left_loop, BOW), fill(right_loop, BOW)]
    art.append(stroke(polygon(pts((282, 374), (254, 364)))[:-1], BOW_SHADE, 0.3))
    art.append(stroke(polygon(pts((302, 374), (330, 364)))[:-1], BOW_SHADE, 0.3))
    art.append(stroke(polygon(pts((236, 340), (229, 368)))[:-1], BOW_SHINE, 0.55))
    art.append(stroke(polygon(pts((340, 341), (352, 369)))[:-1], BOW_SHINE, 0.55))
    art.append(oval(P(292, 379), 0.5, 0.56, KNOT))
    return "".join(art), "".join(defs)


def main() -> None:
    canvas = SliceCanvas.for_texture("gingerbread")
    body, defs = draw()
    rgba = die_cut(canvas, body, defs)
    print("gingerbread:", check_piece("gingerbread", rgba, canvas.px_per_mm, canvas.anchor_px))
    save_slice("gingerbread", rgba, canvas.px_per_mm, canvas.anchor_px)


if __name__ == "__main__":
    main()
