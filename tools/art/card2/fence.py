"""The white picket fence ("fence") for card2; the engine uses it four times.

One side of the fence square: pointed pickets on two rails, cut from cream
card. The sides cross at s = -m and s = +m, where the end pickets stand, so
at each corner two end pickets meet as a corner post. Paper past a glued
corner would be pressed into the page as the card shuts unless it stays
above (|s| - m) / sqrt(2), so the outer foot of each end picket is cut away
(see lib.alpha.lint_chamfer).

Run with:  python3 tools/build_assets.py --card card2 fence
"""
from lib.alpha import lint_chamfer, lint_thin_features, save_slice
from lib.paths import geometry
from lib.svgraster import SliceCanvas

PAPER = "#F7F3E6"          # the fence card
SHADE = "#E4DDC9"          # a breath of shading under the rails and at picket feet
EDGE = "#D9D1BA"           # hairline that separates pickets from rails

PICKETS = 10               # per side, end pickets centred on the corners
PICKET_W = 3.7
HEIGHT = 21.0
POINT_FROM = 17.3          # where a picket starts to taper to its point
RAILS = ((3.8, 7.1), (11.8, 15.0))   # (bottom, top) of the lower and upper rail
FOOT_CUT = 2.0             # how much of an end picket's outer foot is cut away


def picket(cx: float, cut_left: bool = False, cut_right: bool = False) -> str:
    half = PICKET_W / 2
    left, right = cx - half, cx + half
    pts = []
    if cut_left:
        pts += [(left + FOOT_CUT * 0.9, 0), ]
        pts_left_foot = [(left, FOOT_CUT)]
    else:
        pts += [(left, 0)]
        pts_left_foot = []
    if cut_right:
        right_foot = [(right - FOOT_CUT * 0.9, 0), (right, FOOT_CUT)]
    else:
        right_foot = [(right, 0)]
    outline = pts + right_foot + [(right, POINT_FROM), (cx, HEIGHT), (left, POINT_FROM)] + pts_left_foot
    return "M" + " L".join(f"{x:.3f},{y:.3f}" for x, y in outline) + " Z"


def build_fence():
    """Returns (rgba, canvas) for one fence side."""
    m = geometry()["lattice"]["m"]
    canvas = SliceCanvas.for_texture("fence")
    pitch = 2 * m / (PICKETS - 1)
    centres = [-m + i * pitch for i in range(PICKETS)]
    end = PICKET_W / 2
    body = []
    # Rails first, then the pickets over them, as on a real fence seen from outside.
    for bottom, top in RAILS:
        body.append(f'<rect x="{-m - end:.3f}" y="{bottom}" width="{2 * (m + end):.3f}" height="{top - bottom}" '
                    f'fill="{PAPER}"/>')
        body.append(f'<rect x="{-m - end:.3f}" y="{bottom}" width="{2 * (m + end):.3f}" height="0.5" fill="{SHADE}"/>')
    for i, cx in enumerate(centres):
        d = picket(cx, cut_left=(i == 0), cut_right=(i == PICKETS - 1))
        body.append(f'<path d="{d}" fill="{PAPER}" stroke="{EDGE}" stroke-width="0.18" stroke-linejoin="round"/>')
    rgba = canvas.render("".join(body))
    # Hard paper edge: the engine alpha-tests at one half.
    return rgba, canvas, m


def main() -> None:
    rgba, canvas, m = build_fence()
    problems = lint_chamfer(rgba, canvas.px_per_mm, canvas.anchor_px, m)
    if problems:
        raise ValueError("fence: " + "; ".join(problems))
    save_slice("fence", rgba, canvas.px_per_mm, canvas.anchor_px)
    print(f"  fence: {rgba.shape[1]}x{rgba.shape[0]} px, fold clearance ok, "
          f"lint {lint_thin_features(rgba, canvas.px_per_mm)}")
